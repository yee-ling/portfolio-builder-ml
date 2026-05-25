import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from typing import Any, Dict

path = "../datasets/canvas-vae_crello-dataset-v2/"

## use all (train + val + test)
all_files = tf.io.gfile.glob(path + "*.tfrecord")

full_dataset = tf.data.TFRecordDataset(
    all_files
)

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

## normalized 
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
            obj["fill"] = rgb_to_hex(example["color"][i])

        objects.append(obj)

    return {
    "canvas_width": int(example["canvas_width"]),
    "canvas_height": int(example["canvas_height"]),
    "objects": objects
    }