"""Functional Clustering：EM 拟合（funclu）与可视化（plot）。

注意：绘图相关的导出**故意不做急切导入**。``plot`` 会拉起 matplotlib，而它与
``funclu`` 本身并无耦合。若在这里急切导入，在 Streamlit Cloud 上多个页面/会话
并发加载时容易触发跨线程的循环导入死锁（``_frozen_importlib._DeadlockError``）。

因此改用 PEP 562 的模块级 ``__getattr__`` 按需导入，既保持
``from idopnetwork.clustering import plot_bic_elbow`` 的写法可用，
又不把绘图依赖强绑到 ``funclu`` 上。
"""

from idopnetwork.clustering.funclu import FunClu, compute_bic_scores

__all__ = [
    "FunClu",
    "compute_bic_scores",
    "plot_bic_elbow",
]

_LAZY_PLOT_EXPORTS = frozenset({
    "plot_bic_elbow",
})


def __getattr__(name: str):
    """按需从 ``idopnetwork.clustering.plot`` 取绘图函数（PEP 562）。"""
    if name in _LAZY_PLOT_EXPORTS:
        from idopnetwork.clustering import plot as _plot

        return getattr(_plot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
