import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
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

def get_bbox(obj):

    width = obj["width"] * obj.get("scaleX", 1)
    height = obj["height"] * obj.get("scaleY", 1)

    x1 = obj["left"]
    y1 = obj["top"]

    x2 = x1 + width
    y2 = y1 + height

    return (x1, y1, x2, y2)


def is_overlap(box1, box2):

    return not (
        box1[2] <= box2[0]
        or box1[0] >= box2[2]
        or box1[3] <= box2[1]
        or box1[1] >= box2[3]
    )


def extract_layout_features(layout):

    objects = layout.get("objects", [])

    canvas_width = layout.get("canvas_width", 800)
    canvas_height = layout.get("canvas_height", 400)

    if not objects:
        return None

    bboxes = []
    areas = []
    overlap_count = 0
    lefts = []
    tops = []
    text_count = 0
    image_count = 0
    shape_count = 0
    total_area = 0

    for obj in objects:
        # Clip values to valid range (templates may have tiny overflow)
        left = max(0, min(1, obj.get("left", 0)))
        top = max(0, min(1, obj.get("top", 0)))
        width = max(0, min(1, obj.get("width", 0)))
        height = max(0, min(1, obj.get("height", 0)))
        
        # Create a corrected object
        corrected_obj = {
            "left": left,
            "top": top,
            "width": width,
            "height": height,
            "scaleX": obj.get("scaleX", 1),
            "scaleY": obj.get("scaleY", 1),
            "type": obj.get("type", ""),
        }
        bbox = get_bbox(obj)
        bboxes.append(bbox)

        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        areas.append(area)
        total_area += area

        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2

        # CRITICAL FIX: Don't normalize again!
        # Coordinates should already be normalized (0-1)
        lefts.append(center_x)  # Just store as-is
        tops.append(center_y)   # Just store as-is

        # lefts.append(center_x / canvas_width)
        # tops.append(center_y / canvas_height)
        
        obj_type = obj.get("type", "").lower()

        # Fabric.js types
        text_types = [
            "textbox",
            "text",
            "i-text",
            "textelement"
        ]

        image_types = [
            "image"
        ]

        shape_types = [
            "rect",
            "circle",
            "triangle",
            "polygon",
            "line",
            "svgelement",
            "coloredbackground"
        ]

        if obj_type in text_types:
            text_count += 1

        elif obj_type in image_types:
            image_count += 1

        else:
            shape_count += 1

        # obj_type = obj.get("type", "").lower()

        # if "text" in obj_type:
        #     text_count += 1
        # elif "image" in obj_type:
        #     image_count += 1
        # else:
        #     shape_count += 1

    # overlaps
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if is_overlap(bboxes[i], bboxes[j]):
                overlap_count += 1

    total_pairs = max(
        (len(objects) * (len(objects) - 1)) / 2,
        1
    )

    overlap_ratio = overlap_count / total_pairs

    # coverage
    canvas_area = canvas_width * canvas_height
    coverage_ratio = total_area / canvas_area

    # balance
    left_weight = 0
    right_weight = 0

    center_x = canvas_width / 2

    for bbox in bboxes:

        x_center = (bbox[0] + bbox[2]) / 2

        area = (
            (bbox[2] - bbox[0]) *
            (bbox[3] - bbox[1])
        )

        if x_center < center_x:
            left_weight += area
        else:
            right_weight += area

    balance_score = 1 - abs(
        left_weight - right_weight
    ) / max(total_area, 1)

    # alignment
    alignment_score = len(set(
        round(x, 1) for x in lefts
    )) / len(lefts)

    return {

        "num_elements": len(objects),

        "overlap_ratio": overlap_ratio,

        "coverage_ratio": coverage_ratio,

        "avg_area":
            np.mean(areas),

        "size_variance":
            np.var(areas),

        "balance_score":
            balance_score,

        "alignment_score":
            alignment_score,

        "spacing_variance":
            np.var(lefts + tops),

        "text_ratio":
            text_count / len(objects),

        "image_ratio":
            image_count / len(objects),

        "shape_ratio":
            shape_count / len(objects),
    }
