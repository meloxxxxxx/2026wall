"""
基于二维颜色波动的照片墙排列。

不预设目标色场，只在现有图片的置换上降低相邻格子的 Lab 色差
（四邻接 L2），并用模拟退火保留终温，使墙面整齐但仍像随机排布。
另加径向项：越靠近中心越鼓励高亮度、高饱和度，避免暗灰图片堆在中间。
"""
import os
import re
import random
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def parse_binary_matrix(text):
    cleaned = re.sub(r"\s+", ",", text.strip())
    cleaned = cleaned.replace("[,", "[").replace(",]", "]")
    return np.array(eval(cleaned), dtype=int)


def crop_to_square(image):
    width, height = image.size
    min_dim = min(width, height)
    left = (width - min_dim) / 2
    top = (height - min_dim) / 2
    right = (width + min_dim) / 2
    bottom = (height + min_dim) / 2
    return image.crop((left, top, right, bottom))


def rgb_to_lab(rgb):
    """sRGB (0-255) -> Lab，支持 (3,) 或 (N, 3)。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    squeeze = rgb.ndim == 1
    if squeeze:
        rgb = rgb[None, :]

    x = np.clip(rgb / 255.0, 0.0, 1.0)
    linear = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    xyz = linear @ np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])

    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3.0 * delta ** 2) + 4.0 / 29.0)
    lab = np.stack([
        116.0 * f[:, 1] - 16.0,
        500.0 * (f[:, 0] - f[:, 1]),
        200.0 * (f[:, 1] - f[:, 2]),
    ], axis=1)
    return lab[0] if squeeze else lab


def mean_lab_and_rgb(image, sample_size=48):
    small = image.convert("RGB").resize((sample_size, sample_size), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float64).reshape(-1, 3)
    mean_rgb = rgb.mean(axis=0)
    return rgb_to_lab(mean_rgb), mean_rgb


def load_images(image_folder, cell_size):
    names = [
        f for f in os.listdir(image_folder)
        if f.lower().endswith(("png", "jpg", "jpeg"))
    ]
    loaded = []
    for name in names:
        path = os.path.join(image_folder, name)
        try:
            img = ImageOps.exif_transpose(Image.open(path))
            img = crop_to_square(img).convert("RGB")
            img = img.resize(cell_size, Image.Resampling.LANCZOS)
            lab, mean_rgb = mean_lab_and_rgb(img)
            loaded.append({
                "image": img,
                "lab": lab,
                "mean_rgb": mean_rgb,
                "source_id": len(loaded),
                "name": name,
            })
        except Exception:
            continue
    if not loaded:
        raise ValueError("无法加载任何图片")
    return loaded


def occupied_slots(binary_matrix):
    rows, cols = binary_matrix.shape
    slots = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if binary_matrix[r, c] == 1
    ]
    index_of = {pos: i for i, pos in enumerate(slots)}
    neighbors = [[] for _ in slots]
    edges = []
    for i, (r, c) in enumerate(slots):
        for dr, dc in ((0, 1), (1, 0)):
            nxt = (r + dr, c + dc)
            j = index_of.get(nxt)
            if j is None:
                continue
            neighbors[i].append(j)
            neighbors[j].append(i)
            edges.append((i, j))
    return slots, neighbors, edges


def slot_center_weights(slots, rows, cols):
    """中心权重 ∈ (0, 1]，格子越靠中心越大。"""
    cy, cx = (rows - 1) / 2.0, (cols - 1) / 2.0
    coords = np.asarray(slots, dtype=np.float64)
    dist = np.hypot(coords[:, 0] - cy, coords[:, 1] - cx)
    dist_max = max(float(np.hypot(cy, cx)), 1.0)
    sigma = 0.38 * dist_max
    weights = np.exp(-(dist / sigma) ** 2)
    return weights / max(float(weights.max()), 1e-6)


def lab_chroma(labs):
    return np.hypot(labs[:, 1], labs[:, 2])


def ring_stats(slots, values, rows, cols):
    cy, cx = (rows - 1) / 2.0, (cols - 1) / 2.0
    coords = np.asarray(slots, dtype=np.float64)
    dist = np.hypot(coords[:, 0] - cy, coords[:, 1] - cx)
    med = np.median(dist)
    values = np.asarray(values, dtype=np.float64)
    inner = values[dist <= med]
    outer = values[dist > med]
    inner_mean = float(inner.mean()) if len(inner) else 0.0
    outer_mean = float(outer.mean()) if len(outer) else 0.0
    return inner_mean, outer_mean


def build_pool(loaded, n_slots):
    """循环使用图片填满格子，保证每张图都会出现。"""
    n_img = len(loaded)
    order = list(range(n_img))
    random.shuffle(order)

    images, labs, rgbs, source_ids = [], [], [], []
    for i in range(n_slots):
        item = loaded[order[i % n_img]]
        images.append(item["image"])
        labs.append(item["lab"])
        rgbs.append(item["mean_rgb"])
        source_ids.append(item["source_id"])

    perm = list(range(n_slots))
    random.shuffle(perm)
    return (
        [images[i] for i in perm],
        np.array([labs[i] for i in perm], dtype=np.float64),
        np.array([rgbs[i] for i in perm], dtype=np.float64),
        np.array([source_ids[i] for i in perm], dtype=np.int32),
    )


def pair_cost(lab_a, lab_b, sid_a, sid_b, dup_penalty):
    d = lab_a - lab_b
    cost = float(np.dot(d, d))
    if sid_a == sid_b:
        cost += dup_penalty
    return cost


def total_energy(labs, source_ids, edges, dup_penalty, center_w, lum_coeff, sat_coeff):
    color_e = 0.0
    n_dup = 0
    for i, j in edges:
        d = labs[i] - labs[j]
        color_e += float(np.dot(d, d))
        if source_ids[i] == source_ids[j]:
            n_dup += 1
    chroma = lab_chroma(labs)
    chroma_ref = float(np.max(chroma)) if len(chroma) else 1.0
    # 中心越亮、越饱和越好
    lum_e = float(lum_coeff * np.dot(center_w, 100.0 - labs[:, 0]))
    sat_e = float(sat_coeff * np.dot(center_w, chroma_ref - chroma))
    return (
        color_e + n_dup * dup_penalty + lum_e + sat_e,
        color_e, n_dup, lum_e, sat_e,
    )


def swap_delta(i, j, labs, source_ids, neighbors, dup_penalty, center_w, lum_coeff, sat_coeff):
    """交换 i、j 后的能量变化。两格之间的边在交换后代价不变。"""
    if i == j:
        return 0.0
    lab_i, lab_j = labs[i], labs[j]
    sid_i, sid_j = int(source_ids[i]), int(source_ids[j])
    delta = 0.0
    for nb in neighbors[i]:
        if nb == j:
            continue
        delta -= pair_cost(lab_i, labs[nb], sid_i, source_ids[nb], dup_penalty)
        delta += pair_cost(lab_j, labs[nb], sid_j, source_ids[nb], dup_penalty)
    for nb in neighbors[j]:
        if nb == i:
            continue
        delta -= pair_cost(lab_j, labs[nb], sid_j, source_ids[nb], dup_penalty)
        delta += pair_cost(lab_i, labs[nb], sid_i, source_ids[nb], dup_penalty)
    dw = center_w[i] - center_w[j]
    # E 含 sum w*(ref-feat) 时，Δ = coeff * (w_i - w_j) * (feat_i - feat_j)
    delta += lum_coeff * dw * (lab_i[0] - lab_j[0])
    c_i = float(np.hypot(lab_i[1], lab_i[2]))
    c_j = float(np.hypot(lab_j[1], lab_j[2]))
    delta += sat_coeff * dw * (c_i - c_j)
    return delta


def apply_swap(i, j, images, labs, rgbs, source_ids):
    images[i], images[j] = images[j], images[i]
    labs[[i, j]] = labs[[j, i]]
    rgbs[[i, j]] = rgbs[[j, i]]
    source_ids[i], source_ids[j] = source_ids[j], source_ids[i]


def estimate_t0(labs, source_ids, neighbors, dup_penalty, center_w, lum_coeff, sat_coeff, n_samples=250):
    n = len(labs)
    deltas = []
    for _ in range(n_samples):
        i, j = random.randrange(n), random.randrange(n)
        dE = abs(swap_delta(
            i, j, labs, source_ids, neighbors, dup_penalty, center_w, lum_coeff, sat_coeff
        ))
        if dE > 0:
            deltas.append(dE)
    if not deltas:
        return 1.0
    return float(np.median(deltas))


def anneal(
    images,
    labs,
    rgbs,
    source_ids,
    neighbors,
    edges,
    dup_penalty,
    center_w,
    lum_coeff,
    sat_coeff,
    neatness=0.55,
):
    """
    neatness in [0, 1]:
      0   = 几乎保持随机
      1   = 尽量光滑（仍保留一点终温）
    """
    neatness = float(np.clip(neatness, 0.0, 1.0))
    n = len(labs)
    energy, color_e0, n_dup0, lum_e0, sat_e0 = total_energy(
        labs, source_ids, edges, dup_penalty, center_w, lum_coeff, sat_coeff
    )
    e0 = energy

    n_steps = int(n * (60 + 420 * neatness))
    t0 = estimate_t0(
        labs, source_ids, neighbors, dup_penalty, center_w, lum_coeff, sat_coeff
    )
    # 终温随 neatness 下降，但不降到 0，用来保留随机感
    t_final = t0 * (10 ** (-(0.6 + 1.8 * neatness)))
    decay = (t_final / t0) ** (1.0 / max(n_steps, 1))
    temperature = t0

    accepted = 0
    for step in range(n_steps):
        i = random.randrange(n)
        j = random.randrange(n)
        dE = swap_delta(
            i, j, labs, source_ids, neighbors, dup_penalty, center_w, lum_coeff, sat_coeff
        )
        if dE <= 0 or random.random() < np.exp(-dE / max(temperature, 1e-12)):
            apply_swap(i, j, images, labs, rgbs, source_ids)
            energy += dE
            accepted += 1
        temperature *= decay

        if (step + 1) % max(n_steps // 5, 1) == 0:
            print(
                f"  退火 {step + 1}/{n_steps}  "
                f"E={energy:.1f} ({energy / e0:.2%} of start)  T={temperature:.2f}"
            )

    energy, color_e, n_dup, lum_e, sat_e = total_energy(
        labs, source_ids, edges, dup_penalty, center_w, lum_coeff, sat_coeff
    )
    print(
        f"波动能量: {e0:.1f} -> {energy:.1f} ({energy / e0:.2%})  "
        f"色差项 {color_e0:.1f} -> {color_e:.1f}  "
        f"中心亮度项 {lum_e0:.1f} -> {lum_e:.1f}  "
        f"中心饱和项 {sat_e0:.1f} -> {sat_e:.1f}  "
        f"同图相邻 {n_dup0} -> {n_dup}  "
        f"接受率 {accepted / max(n_steps, 1):.2%}"
    )
    return images, labs, rgbs, source_ids


def render_collage(binary_matrix, slots, images, output_size):
    rows, cols = binary_matrix.shape
    cell_w = output_size[0] // cols
    cell_h = output_size[1] // rows
    collage = Image.new("RGB", output_size, (255, 255, 255))
    for img, (r, c) in zip(images, slots):
        collage.paste(img, (c * cell_w, r * cell_h))
    return collage


def render_color_preview(binary_matrix, slots, rgbs, zoom=28):
    rows, cols = binary_matrix.shape
    preview = Image.new("RGB", (cols * zoom, rows * zoom), (255, 255, 255))
    draw = ImageDraw.Draw(preview)
    for rgb, (r, c) in zip(rgbs, slots):
        color = tuple(int(np.clip(v, 0, 255)) for v in rgb)
        draw.rectangle(
            [c * zoom, r * zoom, (c + 1) * zoom - 1, (r + 1) * zoom - 1],
            fill=color,
        )
    return preview


def create_fluctuation_collage(
    binary_matrix,
    image_folder,
    output_size=(8000, 8000),
    neatness=0.55,
    center_brightness=1.0,
    center_saturation=1.0,
    seed=None,
):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    rows, cols = binary_matrix.shape
    cell_size = (output_size[0] // cols, output_size[1] // rows)
    print("加载图片...")
    loaded = load_images(image_folder, cell_size)
    slots, neighbors, edges = occupied_slots(binary_matrix)
    n_slots = len(slots)
    print(f"图片 {len(loaded)} 张，占用格子 {n_slots} 个，邻接边 {len(edges)} 条")

    images, labs, rgbs, source_ids = build_pool(loaded, n_slots)
    center_w = slot_center_weights(slots, rows, cols)

    # 同图相邻的惩罚要高于「两张不同图碰巧色近」的收益，否则副本会粘成一块
    if n_slots >= 2:
        i1 = np.random.randint(0, n_slots, size=400)
        i2 = np.random.randint(0, n_slots, size=400)
        d = labs[i1] - labs[i2]
        pair_scale = float(np.median(np.sum(d * d, axis=1)))
        chroma = lab_chroma(labs)
        dw = center_w[i1] - center_w[i2]
        lum_unit = float(np.median(np.abs(dw * (labs[i1, 0] - labs[i2, 0]))))
        sat_unit = float(np.median(np.abs(dw * (chroma[i1] - chroma[i2]))))
    else:
        pair_scale = 1.0
        lum_unit = 1.0
        sat_unit = 1.0
        chroma = lab_chroma(labs)
    dup_penalty = 2.0 * max(pair_scale, 1.0)
    # 把中心亮度 / 饱和度项的典型交换幅度，拉到与色差项同一量级
    lum_coeff = (
        float(center_brightness) * 0.55 * pair_scale / max(lum_unit, 1e-6)
        if center_brightness
        else 0.0
    )
    sat_coeff = (
        float(center_saturation) * 0.55 * pair_scale / max(sat_unit, 1e-6)
        if center_saturation
        else 0.0
    )

    inner_l0, outer_l0 = ring_stats(slots, labs[:, 0], rows, cols)
    inner_c0, outer_c0 = ring_stats(slots, chroma, rows, cols)
    print(
        f"模拟退火 neatness={neatness}  "
        f"center_brightness={center_brightness} lum_coeff={lum_coeff:.2f}  "
        f"center_saturation={center_saturation} sat_coeff={sat_coeff:.2f}"
    )
    print(
        f"退火前  内圈亮度 {inner_l0:.1f} / 外圈 {outer_l0:.1f}  "
        f"内圈饱和 {inner_c0:.1f} / 外圈 {outer_c0:.1f}"
    )
    images, labs, rgbs, source_ids = anneal(
        images, labs, rgbs, source_ids,
        neighbors, edges, dup_penalty, center_w, lum_coeff, sat_coeff,
        neatness=neatness,
    )
    inner_l1, outer_l1 = ring_stats(slots, labs[:, 0], rows, cols)
    inner_c1, outer_c1 = ring_stats(slots, lab_chroma(labs), rows, cols)
    print(
        f"退火后  内圈亮度 {inner_l1:.1f} / 外圈 {outer_l1:.1f}  "
        f"内圈饱和 {inner_c1:.1f} / 外圈 {outer_c1:.1f}"
    )
    collage = render_collage(binary_matrix, slots, images, output_size)
    preview = render_color_preview(binary_matrix, slots, rgbs)
    return collage, preview

MATRIX_TEXT = '''
[[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 1 1 1] 
[1 1 1 1 1 0 1 0 1 0 1 1 1 0 1 0 1 1 1 1 1] 
[1 1 1 0 0 0 1 0 1 0 1 0 0 0 1 0 0 0 1 1 1] 
[1 1 1 0 1 1 1 0 1 0 1 0 1 1 1 0 1 0 1 1 1] 
[1 1 1 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 
[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]]
'''


if __name__ == "__main__":
    binary_matrix = parse_binary_matrix(MATRIX_TEXT)
    os.makedirs("results", exist_ok=True)

    collage, preview = create_fluctuation_collage(
        binary_matrix,
        image_folder="images",
        output_size=(5700, 5700),
        neatness=0.7,
        center_brightness=1.0,
        center_saturation=1.0,
        seed=4190,
    )

    out_path = "results/2026wall.jpg"
    preview_path = "results/2026wall_preview.jpg"
    collage.save(out_path, quality=92)
    preview.save(preview_path)
    print(f"完成：{out_path}")
    print(f"色块预览：{preview_path}")
    preview.show()
