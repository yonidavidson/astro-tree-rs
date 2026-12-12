"""Optional Matplotlib viewer for compact trees."""
import numpy as np


def view(tree, *, channel=None, cmap="magma"):
    """Return a figure. Click a pixel or branch to highlight its subtree, scroll to change planes."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    if not len(tree):
        raise ValueError("no structures to display")
    cube = tree.data.ndim == 3
    depth = tree.data.shape[0] if cube else 1
    z = depth//2 if channel is None else channel
    if not isinstance(z, (int, np.integer)) or not 0 <= z < depth:
        raise ValueError("channel outside image")
    fig, (sky, plot) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    def plane(a):
        return a[z] if cube else a
    im = sky.imshow(plane(tree.data), origin="lower", cmap=cmap)
    overlay = sky.imshow(np.zeros(im.get_array().shape), origin="lower",
                         vmin=0, vmax=1, cmap="winter", alpha=0)
    # Assign contiguous ranges of leaf positions in depth-first order.
    order, stack = [], tree.roots[::-1]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(reversed(tree.children[i]))
    parents = {c:i for i in order for c in tree.children[i]}
    x = {i:k for k, i in enumerate(i for i in order if not tree.children[i])}
    h = tree.heights
    base = tree.params['min_value']
    lines = []
    for i in reversed(order):
        kids = tree.children[i]
        if kids:
            x[i] = (x[kids[0]] + x[kids[-1]])/2
            lines.append([(x[kids[0]], h[i]), (x[kids[-1]], h[i])])
    plot.add_collection(LineCollection(lines, colors="0.55"))
    segments = [[(x[i], h[parents[i]] if i in parents else base), (x[i], h[i])] for i in order]
    branches = LineCollection(segments, colors="#206589", picker=5)
    plot.add_collection(branches)
    plot.autoscale_view()
    plot.set(xlabel="Leaf order", ylabel="Intensity", title="Click a vertical branch")
    selected = set()

    def refresh():
        labels = plane(tree.index_map)
        mask = np.isin(labels, list(selected)) if selected else np.zeros(labels.shape, bool)
        overlay.set_data(mask)
        overlay.set_alpha(.55 * mask)
        sky.set_title((f"Channel {z} · " if cube else "") +
                      (f"{len(selected)} selected structures" if selected else "Click a pixel"))
        branches.set_colors(["#fc7624" if i in selected else "#206589" for i in order])
        fig.canvas.draw_idle()

    def select(i):
        selected.clear()
        todo = [i] if i >= 0 else []
        while todo:
            j = todo.pop()
            selected.add(j)
            todo.extend(tree.children[j])
        refresh()

    def click(event):
        if event.inaxes is sky and event.button == 1:
            row, col = round(event.ydata), round(event.xdata)
            labels = plane(tree.index_map)
            if 0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]:
                select(int(labels[row, col]))

    def pick(event):
        if event.artist is branches and len(event.ind):
            select(order[event.ind[0]])

    def scroll(event):
        nonlocal z
        if cube and event.inaxes is sky:
            z = int(np.clip(z + np.sign(event.step), 0, depth-1))
            im.set_data(plane(tree.data))
            im.autoscale()
            refresh()

    for name, handler in [('button_press_event', click), ('pick_event', pick), ('scroll_event', scroll)]:
        fig.canvas.mpl_connect(name, handler)
    refresh()
    return fig
