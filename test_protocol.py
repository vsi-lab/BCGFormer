import unittest, tempfile, sys, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch, h5py, scipy.io
import main as m


class Protocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.random.default_rng(1).random((20, 25, 16)).astype("float32")
        self.y = np.where(np.indices((20, 25))[0] < 10, 3, 7)
        self.img = self.mat("image", self.x)
        self.gt = self.mat("gt", self.y)

    def mat(self, name, x):
        path = self.root / (name + ".mat")
        scipy.io.savemat(path, {name: x})
        return str(path)

    def test_boundary(self):
        t, y, o, n = m.filter_test(
            (20, 25),
            np.array([[0, 0]]),
            np.array([[4, 4], [5, 0]]),
            np.array([0, 0]),
            5,
            True,
        )
        self.assertEqual((t.tolist(), o, n), ([[5, 0]], 0, 1))
        with self.assertRaises(ValueError):
            m.filter_test(
                (20, 25),
                np.array([[0, 0]]),
                np.array([[4, 4], [5, 0]]),
                np.array([0, 1]),
                5,
                True,
            )

    def test_masks(self):
        with self.assertRaises(ValueError):
            m.load_houston_official_split(self.gt, self.gt)
        with self.assertRaises(ValueError):
            m.load_dataset(self.img, self.mat("bad", self.y.T))

    def test_hdf(self):
        f = self.root / "hdf.mat"
        with h5py.File(f, "w") as d:
            d.create_dataset("image", data=self.x.T).attrs["MATLAB_class"] = "single"
        np.testing.assert_array_equal(m.load_dataset(f, self.gt)[0], self.x)

    def test_paper_model(self):
        model = m.build_model(103, 9, 5)
        self.assertEqual(
            (len(model.blocks), model.embed_dim, model.num_heads, model.mlp_ratio),
            (3, 64, 4, 2),
        )
        y = torch.tensor([0, 1])
        out = model(torch.randn(2, 103, 5, 5), y)
        torch.testing.assert_close(
            out["loss"],
            torch.nn.functional.cross_entropy(out["logits"], y, label_smoothing=0.1),
        )
        out["loss"].backward()
        for block in model.blocks:
            self.assertIsNotNone(block["qkv"].weight.grad)

    def test_legacy_checkpoint(self):
        old = m.build_model(16, 2, 5, depth=2, label_smoothing=0.0).eval()
        restored = m.model_from_checkpoint(
            dict(
                state_dict=old.state_dict(), channels=16, classes=[3, 7], window_size=5
            )
        )
        x = torch.randn(2, 16, 5, 5)
        torch.testing.assert_close(old(x)["logits"], restored(x)["logits"])

    def test_cli(self):
        for mode in ["pavia", "houston", "pavia"]:
            args = [
                "main",
                "--dataset",
                mode,
                "--epochs",
                "1",
                "--train_samples",
                "3",
                "--image",
                self.img,
                "--save_path",
                str(self.root),
                "--deterministic",
            ]
            if mode == "houston":
                a = np.indices(self.y.shape)[1] == 0
                args += [
                    "--gt",
                    self.mat("train", self.y * a),
                    "--houston_test_gt",
                    self.mat("test", self.y * ~a),
                    "--disjoint",
                    "--save_maps",
                ]
            else:
                args += ["--gt", self.gt]
            with patch.object(sys, "argv", args), patch.object(
                torch.cuda, "is_available", return_value=False
            ):
                m.main()
            folder = (
                max(self.root.glob(mode + "_*"), key=lambda p: p.stat().st_mtime_ns)
                / "seed_0"
            )
            cfg = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
            self.assertEqual((cfg["depth"], cfg["label_smoothing"]), (3, 0.1))
            model = m.model_from_checkpoint(cfg)
            split = np.load(folder / "split.npz")
            self.assertFalse(
                set(map(tuple, split["train"])) & set(map(tuple, split["test"]))
            )
            p = np.load(folder / "predictions.npz")
            raw = m.extract_patches(self.x, split["test"])
            lo, hi = cfg["bounds"]
            x = torch.tensor(((raw - lo) / (hi - lo + 1e-8)).transpose(0, 3, 1, 2))
            with torch.no_grad():
                np.testing.assert_array_equal(
                    model(x)["logits"].argmax(1).numpy(), p["prediction"]
                )
            stats = json.loads((folder / "metrics.json").read_text())
            self.assertAlmostEqual(
                stats["oa"], float((p["truth"] == p["prediction"]).mean())
            )
            if mode == "houston":
                self.assertEqual((stats["overlap"], stats["excluded"]), (0, 80))
                self.assertTrue(list(folder.parent.glob("*.png")))
        runs = list(self.root.glob("pavia_*/seed_0/predictions.npz"))
        self.assertEqual(len(runs), 2)
        np.testing.assert_array_equal(*[np.load(f)["prediction"] for f in runs])
