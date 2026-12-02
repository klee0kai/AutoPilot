import os
import sys

from keras.preprocessing import image
import numpy as np
import keras
import RoadSign.utils.utils as utils
from keras.models import load_model
import tensorflow as tf

MobileNetV2_PATH = "log/models/MobileNetV2_{input_size}_{classes}.h5"


def getModel(inputSize, classesCount=1000, autoSave=True, path=None):
    """

    Get a neural network model for training.

    :param inputSize: size for input images. min valid value = 75
            expected as an array [sizeW, sizeH, channelsCount]
    :return:
    """
    if (path is None):
        path = MobileNetV2_PATH.format(input_size=str(inputSize), classes=str(classesCount))
    if (os.path.exists(path)):
        model = load_model(path)
        model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
        return model

    model = keras.applications.mobilenet_v2.MobileNetV2(input_shape=None, alpha=1.0, depth_multiplier=1,
                                                        input_tensor=keras.Input(shape=inputSize),
                                                        include_top=True,
                                                        weights='imagenet' if classesCount == 1000 else None,
                                                        pooling=None, classes=classesCount)
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))

    if (autoSave):
        model.save(path)
    return model


def decodeClasses(predictedClasses, top=3, customClasses=None):
    """
    Decode predicted classes returned by this model.

    :param predictedClasses:
    :param customClasses: must always be used if the model is not trained on ImageNet
    :return:
    """
    if (not customClasses is None):
        decodedClasses = []
        for predictClass in predictedClasses:
            mapClasses = [{
                "className": ("i" + str(i), customClasses[i], pred),
                "pred": pred
            } for i, pred in enumerate(predictClass)]
            mapClassesBest = sorted(mapClasses, key=lambda k: k['pred'], reverse=True)
            decodedClasses += [[cl["className"] for cl in mapClassesBest[:top]]]
        return decodedClasses

    return keras.applications.mobilenet_v2.decode_predictions(predictedClasses, top=top)


def preprocess_images(imgs):
    x = np.array([image.img_to_array(img) for img in imgs])
    return keras.applications.xception.preprocess_input(x)


def predict(model, img):
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    preds = model.predict(x)

    return preds
