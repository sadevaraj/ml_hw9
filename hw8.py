#Question 1 — look at the ONNX graph  
#Load the model with ONNX Runtime and look at session.get_inputs() and session.get_outputs(). What is the output node name?
import onnxruntime as ort

session = ort.InferenceSession("hair_classifier_v1.onnx")
print(session.get_inputs())
print(session.get_outputs())
output_node_name = session.get_outputs()[0].name
print("Output node name:", output_node_name)


from io import BytesIO
from urllib import request

import numpy as np
from PIL import Image


def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)# here is q2 target size
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]

#Question 3 — normalized input
'''Download sample.jpeg, run prepare_image, and report the first value of the R channel (tensor[0, 0, 0, 0]) rounded to three decimal places. The grader accepts an absolute error of 0.01.'''
image = Image.open("sample.jpeg").convert("RGB")
tensor = prepare_image(image)
print("Q3 :" + str(round(tensor[0, 0, 0, 0], 3))) 

#Q4
'''Report the output probability rounded to three decimal places. The grader
accepts an absolute error of `0.02`. Because the model, image, and preprocessing
are checksummed and CPU inference is used, this is no longer a choice between
platform-dependent options.'''

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)
output = session.run(
    ["output"],
    {"input": prepare_image(image)},
)[0]

print(f"Q4: {output.item():.3f}")