"""Small-grid spatial primitives, always using original row-major positions."""

import math


def distance(a, b, width):
    ar, ac = divmod(a, width)
    br, bc = divmod(b, width)
    return max(abs(ar - br), abs(ac - bc))


def square_neighbors(index, grid_shape, radius):
    height, width = grid_shape
    row, col = divmod(index, width)
    for r in range(max(0, row - radius), min(height, row + radius + 1)):
        for c in range(max(0, col - radius), min(width, col + radius + 1)):
            yield r * width + c


def _four_neighbors(index, grid_shape):
    height, width = grid_shape
    row, col = divmod(index, width)
    if row > 0:
        yield index - width
    if col > 0:
        yield index - 1
    if col + 1 < width:
        yield index + 1
    if row + 1 < height:
        yield index + width


def choose_anchors(relevance, grid_shape, count, minimum_distance=0):
    """Keep fewer anchors when spacing prevents count; never relax spacing."""
    selected = []
    for index in sorted(range(len(relevance)), key=lambda i: (-relevance[i], i)):
        if len(selected) >= count:
            break
        if all(distance(index, a, grid_shape[1]) >= minimum_distance for a in selected):
            selected.append(index)
    return selected


def dilate_anchors(anchors, grid_shape, radius):
    return sorted({i for anchor in anchors for i in square_neighbors(anchor, grid_shape, radius)})


def connected_components(indices, grid_shape, link=None):
    """Four-connected components, optionally filtering edges with link(i,j)."""
    unseen = set(indices)
    components = []
    for start in sorted(unseen):
        if start not in unseen:
            continue
        unseen.remove(start)
        stack, members = [start], []
        while stack:
            current = stack.pop()
            members.append(current)
            for neighbor in _four_neighbors(current, grid_shape):
                if neighbor in unseen and (link is None or link(current, neighbor)):
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(sorted(members))
    return components


def cosine_unit(features, a, b):
    """features must already have valid unit rows (normalized once per image)."""
    return min(1., max(-1., math.fsum(x * y for x, y in zip(features[a], features[b]))))


def local_similarity_groups(indices, unit_features, grid_shape, cell_size, threshold,
                            *, similarity_at_least=None):
    width = grid_shape[1]

    def can_link(a, b):
        ar, ac = divmod(a, width)
        br, bc = divmod(b, width)
        same_cell = ar // cell_size == br // cell_size and ac // cell_size == bc // cell_size
        return same_cell and (similarity_at_least(a, b, threshold)
                              if similarity_at_least is not None else
                              cosine_unit(unit_features, a, b) >= threshold)

    return connected_components(indices, grid_shape, can_link)


def find_peaks(indices, salience, grid_shape, threshold, minimum_distance):
    """Merge equal-score 8-connected plateaus, then apply score-ordered NMS.

    A plateau is a regional maximum only when none of its 3x3 boundary
    neighbors inside this region has a greater score. Its lowest original
    index is its representative. NMS keeps distances >= minimum_distance.
    """
    region, unseen = set(indices), set(indices)
    candidates = []
    for start in sorted(region):
        if start not in unseen:
            continue
        unseen.remove(start)
        stack, plateau, has_higher = [start], [start], False
        while stack:
            current = stack.pop()
            for neighbor in square_neighbors(current, grid_shape, 1):
                if neighbor not in region:
                    continue
                if salience[neighbor] > salience[start]:
                    has_higher = True
                elif salience[neighbor] == salience[start] and neighbor in unseen:
                    unseen.remove(neighbor)
                    plateau.append(neighbor)
                    stack.append(neighbor)
        if not has_higher and salience[start] >= threshold:
            candidates.append(min(plateau))
    selected = []
    for index in sorted(candidates, key=lambda i: (-salience[i], i)):
        if all(distance(index, peak, grid_shape[1]) >= minimum_distance for peak in selected):
            selected.append(index)
    return selected
