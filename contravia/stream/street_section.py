"""Cross-section bands on a physical street axis."""

from dataclasses import dataclass

ASPHALT = (0.105, 0.111, 0.117)
GRAVEL = (0.26, 0.22, 0.16)
PAVEMENT = (0.40, 0.38, 0.34)
KERB = (0.48, 0.46, 0.42)
FLOOR = (0.44, 0.41, 0.36)  # a block floor before it is known to be dense enough to pave
MEDIAN = (0.19, 0.24, 0.11)
WHITE = (0.76, 0.75, 0.67)
YELLOW = (0.78, 0.53, 0.12)

# Also bounds the index halo. The production pack is checked against this envelope.
REACH = 64.0
SURFACE_STEP = 4.0


@dataclass(frozen=True)
class Band:
    left: float
    right: float
    color: tuple[float, float, float]
    rise: tuple[float, float] = (0.0, 0.0)
    marking: bool = False


def _layout(profile):
    tags = profile["osm"]
    width = profile["width_m"]
    forward = profile["lanes_forward_osm"] or profile["lanes_forward"]
    backward = profile["lanes_backward_osm"] or profile["lanes_backward"]
    # A single lane on a shared narrow road has no centre stripe.
    lanes = profile["lanes_osm"] or (forward + backward if width >= 5 else 1)
    lanes = max(1, min(lanes, int(max(1, width / 1.8))))
    median = (tags.get("median") in {"yes", "raised", "grass"}
              or tags.get("divider") in {"kerb", "grass"})
    median_width = min(2.0, width * 0.2) if median and forward and backward and lanes >= 2 else 0
    split = min(lanes - 1, max(1, round(lanes * backward / max(1, forward + backward))))
    lane_width = (width - median_width) / lanes
    return lanes, split, median_width, lane_width


def lane_offsets(profile):
    """Return left-to-right lane centres, widths and directions on the OSM axis."""
    count, split, median, width = _layout(profile)
    forward, backward = profile["lanes_forward"], profile["lanes_backward"]
    result = []
    for i in range(count):
        offset = -profile["width_m"] / 2 + (i + 0.5) * width + (median if i >= split else 0)
        if backward and (not forward or i < split or count == 1):
            result.append((-1, i, offset, width))
        if forward and (not backward or i >= split or count == 1):
            result.append((1, i, offset, width))
    return result


def section(profile, *, sidewalks=True):
    """Keep the tagged carriageway width and put tagged side facilities beside it."""
    tags = profile["osm"]
    width = profile["width_m"]
    half = width / 2
    highway = tags["highway"]
    paved = tags.get("surface") not in {"dirt", "earth", "gravel", "unpaved", "ground", "sand"}
    road = ASPHALT if paved else GRAVEL
    lanes, split, median_width, lane_width = _layout(profile)
    forward, backward = profile["lanes_forward"], profile["lanes_backward"]
    bands = []
    left = -half
    for lane in range(1, lanes):
        boundary = -half + lane * lane_width + (median_width if lane > split else 0)
        if median_width and lane == split:
            kerb = min(0.16, median_width / 3)
            end = boundary + median_width
            bands.extend((Band(left, boundary, road),
                          Band(boundary, boundary + kerb, KERB, (0.0, 0.12)),
                          Band(boundary + kerb, end - kerb, MEDIAN, (0.12, 0.12)),
                          Band(end - kerb, end, KERB, (0.12, 0.0))))
            left = end
        elif paved and tags.get("lane_markings") != "no":
            stripe = min(0.06, lane_width / 8)
            color = YELLOW if forward and backward and lane == split else WHITE
            bands.extend((Band(left, boundary - stripe, road),
                          Band(boundary - stripe, boundary + stripe, color, marking=True)))
            left = boundary + stripe
        else:
            bands.append(Band(left, boundary, road))
            left = boundary
    bands.append(Band(left, half, road))

    urban = highway in {"residential", "living_street"}
    for side, sign in (("left", -1), ("right", 1)):
        sidewalk = tags.get("sidewalk:" + side, tags.get("sidewalk", "both" if urban else "no"))
        shoulder = tags.get("shoulder:" + side, tags.get("shoulder"))

        def add(offset, end, color, rise=(0.0, 0.0), *, sign=sign):
            a, b = sorted((sign * offset, sign * end))
            bands.append(Band(a, b, color, rise if sign > 0 else rise[::-1]))

        if sidewalks and sidewalk in {"both", "yes", side}:
            add(half, half + 0.16, KERB, (0.0, 0.12))
            add(half + 0.16, half + 1.8, PAVEMENT, (0.12, 0.12))
        elif shoulder == "paved":
            size = 1.5 if highway in {"motorway", "trunk"} else 0.8
            add(half, half + size, ASPHALT)
    return tuple(sorted(bands, key=lambda band: band.left)), road



def packed_section(profile):
    """Read the physical cross-section shared by the graph and surface."""
    bands = profile.get("bands")
    if bands is None:
        return section(profile, sidewalks=False)
    road = tuple(profile["road_color"])
    half = profile["width_m"] / 2
    result = []
    for a, b, color, rise, marking in bands:
        color = tuple(color)
        # Older packs baked their shoulder width into the junction mouths.
        # Keep that footprint continuous and use the adjoining road material.
        if (b <= -half or a >= half) and color == GRAVEL:
            color = road
        result.append(Band(a, b, color, tuple(rise), marking))
    return tuple(result), road
