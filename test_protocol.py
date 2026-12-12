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
            model = m.build_model(16, 2, 5)
            model.load_state_dict(cfg["state_dict"])
            model.eval()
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
