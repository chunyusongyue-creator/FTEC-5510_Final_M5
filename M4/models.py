"""
models.py — 基学习器工厂（M3 / 项目唯一实现：LightGBM）

proposal §4.3 指定的算法为 XGBoost / LightGBM。本项目**统一使用 LightGBM**，
不做实现回退，保证任何一次运行、任何一份报告都指向同一个算法。

超参（与 RUN_MANIFEST 中记录一致）：
    n_estimators=300 · learning_rate=0.06 · num_leaves=31
    reg_lambda=0.5 · is_unbalance=True · n_jobs=1（单线程，保证可复现）· random_state=seed

环境依赖：LightGBM 在 macOS 上需要 OpenMP 运行库 libomp。
本机通过把 lightgbm 的 @rpath/libomp.dylib 指向 sklearn wheel 自带的副本解决
（install_name_tool，详见 README）。若在干净环境部署，请 `brew install libomp`
或 `conda install -c conda-forge lightgbm`。

用法：
    from models import make_model, describe
    m, backend = make_model(seed=42)
"""
from __future__ import annotations

HPARAMS = dict(n_estimators=300, learning_rate=0.06, num_leaves=31,
               reg_lambda=0.5, n_jobs=1)


def make_model(seed: int = 42):
    """返回 (LightGBM 分类器, "lightgbm")。"""
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        n_estimators=HPARAMS["n_estimators"],
        learning_rate=HPARAMS["learning_rate"],
        num_leaves=HPARAMS["num_leaves"],
        reg_lambda=HPARAMS["reg_lambda"],
        is_unbalance=True,
        n_jobs=HPARAMS["n_jobs"],
        random_state=seed,
        verbose=-1,
    ), "lightgbm"


def describe(seed: int = 42) -> dict:
    """写进 RUN_MANIFEST 的模型描述。"""
    import lightgbm as lgb
    return dict(backend="lightgbm", version=lgb.__version__,
                n_estimators=HPARAMS["n_estimators"],
                learning_rate=HPARAMS["learning_rate"],
                num_leaves=HPARAMS["num_leaves"],
                reg_lambda=HPARAMS["reg_lambda"],
                class_weight="is_unbalance",
                n_jobs=HPARAMS["n_jobs"], random_state=seed)
