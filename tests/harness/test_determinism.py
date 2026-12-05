from conftest import assert_deterministic


def test_render_is_identical_across_thread_counts():
    assert_deterministic(
        """
        import doodla as dd

        @dd.program(size=(400, 300))
        def prog(p, seed: int = 3):
            p.blur(0)
            g = p.layer("noise")
            arr = dd.noise(scale=40).numpy()
            import numpy as np
            rgba = np.stack([arr, arr * 0.5, 1 - arr, np.ones_like(arr)], -1)
            src = dd.Layer.from_numpy(rgba, density=g.density)
            dd._native.composite(g, src)
            g.blur(6)

        img = dd.render(prog, width=400)
        """
    )
