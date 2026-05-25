import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from typing import Any, Dict

def extract_feature(feature: tf.train.Feature) -> Any:
    """Convert tf.train.Feature"""
    if feature.HasField("int64_list"):
        value = [x for x in feature.int64_list.value]
    elif feature.HasField("bytes_list"):
        value = [x for x in feature.bytes_list.value]
    elif feature.HasField("float_list"):
        value = [x for x in feature.float_list.value]
    else:
        raise ValueError("feature is empty")
    return value[0] if len(value) == 1 else value

def extract_sequence_example(serialized: bytes) -> Dict[str, Any]:
    """Parse and convert tf.train.SequenceExample"""
    example = tf.train.SequenceExample()
    example.ParseFromString(serialized)
    output = {}
    for key, feature in example.context.feature.items():
        output[key] = extract_feature(feature)
    for key, feature_list in example.feature_lists.feature_list.items():
        output[key] = [
            extract_feature(feature) for feature in feature_list.feature]
    return output

# RGB to HEX
def rgb_to_hex(color):
    r, g, b = color
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

def crello_to_objects(example):
    objects = []
    length = int(example["length"])

    for i in range(length):

        obj_type = example["type"][i].decode()

        obj = {
            "type": obj_type,
            "left": float(example["left"][i]),
            "top": float(example["top"][i]),
            "width": float(example["width"][i]),
            "height": float(example["height"][i]),
            "opacity": float(example["opacity"][i]),
            "angle": float(example["angle"][i]),
            "scaleX": 1,
            "scaleY": 1,
        }

        # text elements
        if obj_type == "textElement":
            obj["text"] = example["text"][i].decode()
            obj["font"] = example["font"][i].decode()
            obj["fontSize"] = float(example["font_size"][i])
            obj["textAlign"] = example["text_align"][i].decode()

        # svg elements
        elif obj_type == "svgElement":
            # Crello stores color in context
            if "color" in example:
                color = example["color"][i]
                # obj["fill"] = f"rgb({color[0]}, {color[1]}, {color[2]})"
                r, g, b = [int(float(c)) for c in color]
                obj["fill"] = "#{:02x}{:02x}{:02x}".format(r, g, b)
            else:
                obj["fill"] = "#cccccc"

        # bg
        elif obj_type == "coloredBackground":
            color = example["color"][i]
            obj["fill"] = rgb_to_hex(color)

        objects.append(obj)

    return {
    "canvas_width":
        int(example["canvas_width"]),

    "canvas_height":
        int(example["canvas_height"]),

    "objects": objects
}

# def get_bbox(obj):

#     x1 = obj["left"]
#     y1 = obj["top"]

#     width = obj["width"]
#     height = obj["height"]

#     x2 = x1 + width
#     y2 = y1 + height

#     return (x1, y1, x2, y2)

# scaleX / scaleY if frontend resizes - With Precomputed BBox Support
def get_bbox(obj):
    if 'bbox' in obj:
        return obj['bbox']
    
    x1 = obj.get("left", 0)
    y1 = obj.get("top", 0)
    
    # Use pre-scaled width/height (scale already applied in normalization)
    width = obj.get("width", 0)
    height = obj.get("height", 0)
    
    x2 = x1 + width
    y2 = y1 + height
    
    return (x1, y1, x2, y2)
    
# def get_bbox(obj):

#     x1 = obj.get("left", 0)
#     y1 = obj.get("top", 0)

#     width = (
#         obj.get("width", 0)
#         * obj.get("scaleX", 1)
#     )

#     height = (
#         obj.get("height", 0)
#         * obj.get("scaleY", 1)
#     )

#     x2 = x1 + width
#     y2 = y1 + height

#     return (x1, y1, x2, y2)


def is_overlap(box1, box2):

    return not (
        box1[2] <= box2[0]
        or box1[0] >= box2[2]
        or box1[3] <= box2[1]
        or box1[1] >= box2[3]
    )


def extract_layout_features(layout):
    """Extract 13 features from normalized layout (0-1 coordinates)"""
    objects = layout.get("objects", [])
    
    # Don't actually need canvas dimensions for normalized coordinates
    # But keep them for reference
    canvas_width = layout.get("canvas_width", 1)
    canvas_height = layout.get("canvas_height", 1)
    
    if not objects:
        return None
    
    bboxes = []
    areas = []
    overlap_count = 0
    lefts = []
    tops = []
    aspect_ratios_log = []
    text_count = 0
    image_count = 0
    shape_count = 0
    total_area = 0
    
    for obj in objects:
        # Get bbox (already normalized)
        bbox = get_bbox(obj)
        bboxes.append(bbox)
        
        # Area in normalized space (0-1 range)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        areas.append(area)
        total_area += area
        
        # Aspect ratio with log transform (symmetric, stable)
        if height > 1e-6:
            aspect_ratio = np.log((width + 1e-6) / (height + 1e-6))
        else:
            aspect_ratio = 0
        aspect_ratios_log.append(aspect_ratio)
        
        # Center positions (already normalized 0-1)
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        lefts.append(center_x)
        tops.append(center_y)
        
        # Classification
        obj_type = obj.get("type", "").lower()
        
        # Check for text elements
        if "text" in obj_type:
            text_count += 1
        elif "image" in obj_type:
            image_count += 1
        else:
            shape_count += 1
    
    # Overlap calculation
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if is_overlap(bboxes[i], bboxes[j]):
                overlap_count += 1
    
    total_pairs = max((len(objects) * (len(objects) - 1)) / 2, 1)
    overlap_ratio = overlap_count / total_pairs
    
    # Coverage ratio 
    coverage_ratio = min(total_area, 1)
    
    # Balance score 
    left_weight = 0
    right_weight = 0
    center_x_normalized = 0.5  # Always 0.5 in normalized space
    
    for i, bbox in enumerate(bboxes):
        x_center = (bbox[0] + bbox[2]) / 2
        area = areas[i]
        
        if x_center < center_x_normalized:
            left_weight += area
        else:
            right_weight += area
    
    balance_score = 1 - abs(left_weight - right_weight) / max(total_area, 1e-6)
    # Aligned = HIGH score (close to 1), Messy = LOW score (close to 0)
    # alignment_score = 1 / (1 + np.var(lefts) + np.var(tops))
    var_lefts = np.var(lefts) if lefts else 0
    var_tops = np.var(tops) if tops else 0
    alignment_score = 1 / (1 + var_lefts + var_tops)

    # Element density - many elements packed tightly
    element_density = len(objects) / max(total_area, 0.01)
    element_density_log = np.log1p(element_density)
    
    # Aspect ratio variance (log-scaled)
    aspect_ratio_variance = np.var(aspect_ratios_log) if aspect_ratios_log else 0

    # Spacing variance (separate axes then combined)
    spacing_variance = var_lefts + var_tops
    
    return {
        "num_elements": len(objects),
        "overlap_ratio": overlap_ratio,
        "coverage_ratio": coverage_ratio,
        "avg_area": np.mean(areas) if areas else 0,
        "size_variance": np.var(areas) if areas else 0,
        "balance_score": balance_score,  # Scale-invariant
        "alignment_score": alignment_score,  # Scale-invariant
        "spacing_variance": spacing_variance,
        "text_ratio": text_count / max(len(objects), 1),
        "image_ratio": image_count / max(len(objects), 1),
        "shape_ratio": shape_count / max(len(objects), 1),
        "element_density" : element_density_log,
        "aspect_ratio_variance": aspect_ratio_variance,
    }
