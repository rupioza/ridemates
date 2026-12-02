"""Train the two-tower ranker and evaluate it on the fixed dev pools.

Usage: python train.py --scale full [--epochs 60 --lr 1e-3 --dropout 0.2
       --l2 0.0 --tower 64,32,16 --head 16 --batch 256 --tag baseline]

Early stopping tracks dev NDCG@10 (the project's optimizing metric), not loss.
Writes models/<tag>.weights.h5 and results/twotower_<tag>.json.
"""
import argparse
import json

import numpy as np
import tensorflow as tf

from evaluate import load_dataset, per_query_metrics
from features import encode_riders, standardize
from generate import PROJECT_DIR, load_config
from metrics import roc_auc
from model import build_two_tower

# column blocks of the 14-dim encoding (see features.encode_riders)
FEATURE_COLUMNS = {"bike": list(range(0, 5)), "style": list(range(5, 9)),
                   "pace": [9], "miles": [10], "stops": [11],
                   "experience": [12], "weather": [13]}


class DevNDCGEarlyStopping(tf.keras.callbacks.Callback):
    """Stop when dev NDCG@10 stops improving; restore the best weights."""

    def __init__(self, inputs, labels, offsets, k_ndcg, k_prec, patience):
        super().__init__()
        self.inputs = inputs
        self.labels = labels
        self.offsets = offsets
        self.k_ndcg = k_ndcg
        self.k_prec = k_prec
        self.patience = patience
        self.best = -np.inf
        self.best_weights = None
        self.best_epoch = -1
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        scores = self.model.predict(self.inputs, verbose=0).ravel()  # (p,)
        ndcg, _ = per_query_metrics(self.labels, scores, self.offsets,
                                    self.k_ndcg, self.k_prec)
        self.history.append(round(float(ndcg), 4))
        if ndcg > self.best:
            self.best = ndcg
            self.best_weights = self.model.get_weights()
            self.best_epoch = epoch
        elif epoch - self.best_epoch >= self.patience:
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["debug", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--tower", default="64,32,16")
    parser.add_argument("--head", default="16")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--mask", default=None,
                        help="comma list of features to zero out (ablation), "
                             f"from: {','.join(FEATURE_COLUMNS)}")
    parser.add_argument("--seed", type=int, default=None,
                        help="override init/shuffle seed (data stays config-seeded)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    tf.keras.utils.set_random_seed(seed)  # python, numpy, tf, and keras state

    arrays, riders = load_dataset(args.scale, cfg)
    encoded = encode_riders(riders, cfg)                       # (n, 14)
    encoded_std = standardize(encoded, arrays["train_idx"])    # (n, 14)
    if args.mask:
        for name in args.mask.split(","):
            encoded_std[:, FEATURE_COLUMNS[name.strip()]] = 0.0  # train-mean impute

    x_train = [encoded_std[arrays["train_query"]],
               encoded_std[arrays["train_cand"]]]              # 2 x (m, 14)
    y_train = arrays["train_label"].astype("float32")          # (m,)

    dev_inputs = [encoded_std[arrays["dev_query"]],
                  encoded_std[arrays["dev_cand"]]]             # 2 x (p, 14)
    dev_labels = arrays["dev_label"]
    dev_offsets = arrays["dev_offsets"]

    tower_units = [int(u) for u in args.tower.split(",")]
    head_units = [int(u) for u in args.head.split(",")] if args.head else []
    model = build_two_tower(encoded_std.shape[1], tower_units, head_units,
                            args.dropout, args.l2, seed)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                  loss="binary_crossentropy")

    monitor = DevNDCGEarlyStopping(dev_inputs, dev_labels, dev_offsets,
                                   cfg["eval"]["ndcg_k"],
                                   cfg["eval"]["precision_k"], args.patience)
    model.fit(x_train, y_train, batch_size=args.batch, epochs=args.epochs,
              callbacks=[monitor], verbose=0, shuffle=True)

    dev_scores = model.predict(dev_inputs, verbose=0).ravel()  # (p,)
    ndcg, prec = per_query_metrics(dev_labels, dev_scores, dev_offsets,
                                   cfg["eval"]["ndcg_k"],
                                   cfg["eval"]["precision_k"])
    auc = roc_auc(dev_labels, dev_scores)

    tag = args.tag or (f"t{args.tower.replace(',', '-')}_h{args.head}"
                       f"_lr{args.lr}_do{args.dropout}_l2{args.l2}"
                       f"_b{args.batch}")
    models_dir = PROJECT_DIR / "models"
    models_dir.mkdir(exist_ok=True)
    model.save_weights(models_dir / f"{tag}.weights.h5")

    results = {
        "tag": tag, "scale": args.scale, "split": "dev", "seed": seed,
        "oracle_version": cfg["oracle"].get("version", 1),
        "masked_features": args.mask,
        "hyperparams": {"tower": tower_units, "head": head_units,
                        "lr": args.lr, "dropout": args.dropout, "l2": args.l2,
                        "batch": args.batch, "epochs_cap": args.epochs,
                        "patience": args.patience},
        "best_epoch": monitor.best_epoch + 1,
        "epochs_ran": len(monitor.history),
        "dev_ndcg_history": monitor.history,
        "metrics": {f"ndcg@{cfg['eval']['ndcg_k']}": round(ndcg, 4),
                    f"p@{cfg['eval']['precision_k']}": round(prec, 4),
                    "auc": round(auc, 4)},
        "params": int(model.count_params()),
    }
    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"twotower_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"| two_tower[{tag}] | {ndcg:.4f} | {prec:.4f} | {auc:.4f} | "
          f"best_epoch={monitor.best_epoch + 1}/{len(monitor.history)} "
          f"params={model.count_params()}")


if __name__ == "__main__":
    main()
