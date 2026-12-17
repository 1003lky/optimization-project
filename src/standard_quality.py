"""Generate 5,000 MNIST images by ancestral DDPM (400 network evaluations per image)."""

import argparse
import hashlib
from train400 import ROOT, RUNS, STEPS, PILOT, SerialMNIST, schedule, config
from fid5k import (
    DEST,
    FAKE_N,
    WEIGHTS,
    activations,
    stats,
    symmetric_fid,
    load_extractor,
    np,
    torch,
)
from training import make_rng, save_json
from pilot_data import load_digits
from mnist_features import DigitClassifier

BATCH = 64
CHUNK = 10


class Ancestral:
    def __init__(self, model):
        self.model = model
        # Obtain coefficients in double precision before converting to image precision.
        beta = torch.linspace(0.0001, 0.02, 400, dtype=torch.float64, device="cuda")
        alpha = 1 - beta
        ab = alpha.cumprod(0)
        prev = torch.cat((ab.new_ones(1), ab[:-1]))
        c0 = prev.sqrt() * beta / (1 - ab)
        cx = alpha.sqrt() * (1 - prev) / (1 - ab)
        sd = (beta * (1 - prev) / (1 - ab)).sqrt()
        assert abs(c0[0].item() - 1) < 1e-9 and cx[0] == 0 and sd[0] == 0
        c0[0] = 1
        self.coef = torch.stack((ab.sqrt(), (1 - ab).sqrt(), c0, cx, sd), 1).float()
        torch.testing.assert_close(ab.float(), schedule("cuda"))
        self.x = torch.zeros((BATCH, 1, 28, 28), device="cuda")
        self.start = torch.full((1,), 399, dtype=torch.long, device="cuda")
        self.z = torch.zeros((CHUNK, *self.x.shape), device="cuda")

        def segment():
            x = self.x
            for j in range(CHUNK):
                t = self.start - j
                a, s, c0, cx, sd = self.coef.index_select(0, t)[0].unbind()
                epsilon = model(x, t.expand(BATCH))
                clean = ((x - s * epsilon) / a).clamp(-1, 1)
                x = c0 * clean + cx * x + sd * self.z[j]
            self.x.copy_(x)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                segment()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            segment()

    def sample(self, initial, rng):
        self.x.zero_()
        self.x[: len(initial)].copy_(initial)
        for t in range(399, -1, -CHUNK):
            self.z.normal_(generator=rng)
            self.start.fill_(t)
            self.graph.replay()
        assert torch.isfinite(self.x).all()
        return ((self.x[: len(initial)] + 1) * 127.5).round().byte().cpu()

    def check(self, initial):
        rng = make_rng(527443, "cuda")
        x = initial.clone()
        noise = torch.empty_like(self.z)
        for hi in range(399, -1, -CHUNK):
            noise.normal_(generator=rng)
            for j in range(CHUNK):
                t = hi - j
                a, s, c0, cx, sd = self.coef[t].unbind()
                pred = self.model(x, torch.full((BATCH,), t, device=x.device, dtype=torch.long))
                clean = ((x - s * pred) / a).clamp(-1, 1)
                x = c0 * clean + cx * x + sd * noise[j]
        expected = ((x + 1) * 127.5).round().byte().cpu()
        actual = self.sample(initial, make_rng(527443, "cuda"))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1)
        return float((actual != expected).float().mean())


def digit_stats(model, images):
    probs = torch.cat(
        [
            model(x.to("cuda", dtype=torch.float32).div_(127.5).sub_(1)).softmax(1).cpu()
            for x in images.split(256)
        ]
    )
    return (
        (torch.bincount(probs.argmax(1), minlength=10).double() / len(images)).numpy(),
        float((probs.max(1).values >= 0.9).float().mean()),
    )


@torch.inference_mode()
def run(task, single=0):
    config()
    m, seed = RUNS[task]
    out = ROOT / "ddpm400" / f"{m}-s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    steps = [k for k in ([single] if single else STEPS) if not (out / f"quality-{k}.json").exists()]
    if not steps:
        return
    ck = ROOT / "runs" / out.name
    model = SerialMNIST().cuda().eval()
    model.load_state_dict(
        torch.load(ck / f"model-{steps[0]}.pt", map_location="cpu", weights_only=True)
    )
    sampler = Ancestral(model)
    rand = make_rng(7981, "cuda")
    initial = torch.cat(
        [
            torch.randn((min(128, FAKE_N - i), 1, 28, 28), device="cuda", generator=rand)
            for i in range(0, FAKE_N, 128)
        ]
    )
    error = sampler.check(initial[:BATCH])
    net, signature = load_extractor(WEIGHTS, "cuda")
    with np.load(DEST / "reference.npz") as data:
        ref = tuple(data[key + "55000"] for key in ("mean", "cov", "root"))
    fixed = DigitClassifier().cuda().eval()
    saved = torch.load(PILOT / "weights" / "classifier.pt", map_location="cpu", weights_only=True)
    fixed.load_state_dict(saved["weights"])
    _, labels, _, _, test, _ = load_digits(PILOT / "data", "cpu")
    true_hist = (torch.bincount(labels, minlength=10).double() / len(labels)).numpy()
    _, real_high = digit_stats(fixed, test)
    border = np.ones((28, 28), bool)
    border[4:24, 4:24] = False
    for k in steps:
        cp = ck / f"model-{k}.pt"
        model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        rng = make_rng(527443, "cuda")
        fake = torch.cat([sampler.sample(x, rng) for x in initial.split(BATCH)])
        assert tuple(fake.shape) == (5000, 1, 28, 28)
        mean, cov = stats(activations(fake, net))
        fid = symmetric_fid(mean, cov, *ref)
        digits, conf = digit_stats(fixed, fake)
        image_array = fake.numpy()[:, 0]
        img = out / f"images-{k}.npz"
        tmp = img.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, images=image_array)
        tmp.replace(img)
        save_json(
            out / f"quality-{k}.json",
            dict(
                method=m,
                seed=seed,
                step=k,
                sampling_steps=400,
                sampler="ancestral DDPM, fixed posterior variance",
                fid=fid,
                n_fake=5000,
                n_real=55000,
                checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                digit_hist=digits.tolist(),
                train_label_hist=true_hist.tolist(),
                class_tv=float(abs(digits - true_hist).sum() / 2),
                confident_fraction=conf,
                real_confident_fraction=real_high,
                classifier_test_accuracy=saved["test_accuracy"],
                border_mean=float(image_array[:, border].mean() / 255),
                noise_seed=7981,
                reverse_seed=527443,
                inception_sha256=signature,
                eager_difference_fraction=error,
            ),
        )
        print(
            m,
            seed,
            k,
            "FID",
            round(fid, 3),
            "digit TV",
            round(float(abs(digits - true_hist).sum() / 2), 3),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", type=int)
    p.add_argument("--step", type=int, choices=STEPS, default=0)
    a = p.parse_args()
    run(a.task, a.step)
