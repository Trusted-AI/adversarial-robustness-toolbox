# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2018
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
Module providing convenience functions that depend on the type of ART estimators.

These live outside of `art.utils` because `art.utils` is imported by the estimators and therefore must not
import any estimator module itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from art.utils import to_categorical

if TYPE_CHECKING:
    from art.estimators.certification.deep_z import PytorchDeepZ
    from art.estimators.certification.derandomized_smoothing.ablators import (
        BlockAblator,
        ColumnAblator,
    )
    from art.estimators.certification.interval import PyTorchIBPClassifier
    from art.estimators.classification.blackbox import BlackBoxClassifier
    from art.estimators.classification.catboost import CatBoostARTClassifier
    from art.estimators.classification.classifier import (
        Classifier,
        ClassifierClassLossGradients,
        ClassifierDecisionTree,
        ClassifierLossGradients,
        ClassifierNeuralNetwork,
    )
    from art.estimators.classification.detector_classifier import DetectorClassifier
    from art.estimators.classification.ensemble import EnsembleClassifier
    from art.estimators.classification.gpy import GPyGaussianProcessClassifier
    from art.estimators.classification.keras import KerasClassifier
    from art.estimators.classification.lightgbm import LightGBMClassifier
    from art.estimators.classification.pytorch import PyTorchClassifier
    from art.estimators.classification.scikitlearn import (
        ScikitlearnAdaBoostClassifier,
        ScikitlearnBaggingClassifier,
        ScikitlearnClassifier,
        ScikitlearnDecisionTreeClassifier,
        ScikitlearnDecisionTreeRegressor,
        ScikitlearnExtraTreeClassifier,
        ScikitlearnExtraTreesClassifier,
        ScikitlearnGradientBoostingClassifier,
        ScikitlearnLogisticRegression,
        ScikitlearnRandomForestClassifier,
        ScikitlearnSVC,
    )
    from art.estimators.classification.tensorflow import TensorFlowV2Classifier
    from art.estimators.classification.xgboost import XGBoostClassifier
    from art.estimators.generation.tensorflow import TensorFlowV2Generator
    from art.estimators.keras import KerasEstimator
    from art.estimators.object_detection.object_detector import ObjectDetector
    from art.estimators.object_detection.pytorch_faster_rcnn import PyTorchFasterRCNN
    from art.estimators.object_detection.pytorch_object_detector import (
        PyTorchObjectDetector,
    )
    from art.estimators.object_detection.pytorch_yolo import PyTorchYolo
    from art.estimators.object_detection.tensorflow_v2_faster_rcnn import (
        TensorFlowV2FasterRCNN,
    )
    from art.estimators.pytorch import PyTorchEstimator
    from art.estimators.regression.blackbox import BlackBoxRegressor
    from art.estimators.regression.keras import KerasRegressor
    from art.estimators.regression.pytorch import PyTorchRegressor
    from art.estimators.regression.scikitlearn import ScikitlearnRegressor
    from art.estimators.speech_recognition.pytorch_deep_speech import PyTorchDeepSpeech
    from art.estimators.tensorflow import TensorFlowV2Estimator
    from art.experimental.estimators.classification.jax import JaxClassifier

    CLASSIFIER_LOSS_GRADIENTS_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ClassifierLossGradients
        | EnsembleClassifier
        | GPyGaussianProcessClassifier
        | KerasClassifier
        | JaxClassifier
        | PyTorchClassifier
        | ScikitlearnLogisticRegression
        | ScikitlearnSVC
        | TensorFlowV2Classifier
    )

    CLASSIFIER_CLASS_LOSS_GRADIENTS_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ClassifierClassLossGradients
        | EnsembleClassifier
        | GPyGaussianProcessClassifier
        | KerasClassifier
        | PyTorchClassifier
        | ScikitlearnLogisticRegression
        | ScikitlearnSVC
        | TensorFlowV2Classifier
    )

    CLASSIFIER_NEURALNETWORK_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ClassifierNeuralNetwork
        | DetectorClassifier
        | EnsembleClassifier
        | KerasClassifier
        | PyTorchClassifier
        | TensorFlowV2Classifier
    )

    CLASSIFIER_DECISION_TREE_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ClassifierDecisionTree
        | LightGBMClassifier
        | ScikitlearnDecisionTreeClassifier
        | ScikitlearnExtraTreesClassifier
        | ScikitlearnGradientBoostingClassifier
        | ScikitlearnRandomForestClassifier
        | XGBoostClassifier
    )

    CLASSIFIER_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        Classifier
        | BlackBoxClassifier
        | CatBoostARTClassifier
        | DetectorClassifier
        | EnsembleClassifier
        | GPyGaussianProcessClassifier
        | KerasClassifier
        | JaxClassifier
        | LightGBMClassifier
        | PyTorchClassifier
        | ScikitlearnClassifier
        | ScikitlearnDecisionTreeClassifier
        | ScikitlearnExtraTreeClassifier
        | ScikitlearnAdaBoostClassifier
        | ScikitlearnBaggingClassifier
        | ScikitlearnExtraTreesClassifier
        | ScikitlearnGradientBoostingClassifier
        | ScikitlearnRandomForestClassifier
        | ScikitlearnLogisticRegression
        | ScikitlearnSVC
        | TensorFlowV2Classifier
        | XGBoostClassifier
        | CLASSIFIER_NEURALNETWORK_TYPE
    )

    GENERATOR_TYPE: TypeAlias = TensorFlowV2Generator  # pylint: disable=invalid-name

    REGRESSOR_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ScikitlearnRegressor | ScikitlearnDecisionTreeRegressor | PyTorchRegressor | KerasRegressor | BlackBoxRegressor
    )

    OBJECT_DETECTOR_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        ObjectDetector | PyTorchObjectDetector | PyTorchFasterRCNN | PyTorchYolo | TensorFlowV2FasterRCNN
    )

    SPEECH_RECOGNIZER_TYPE: TypeAlias = PyTorchDeepSpeech  # pylint: disable=invalid-name

    PYTORCH_ESTIMATOR_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        PyTorchClassifier
        | PyTorchDeepSpeech
        | PyTorchEstimator
        | PyTorchObjectDetector
        | PyTorchFasterRCNN
        | PyTorchYolo
        | PyTorchRegressor
    )

    PYTORCH_OBJECT_DETECTOR_TYPE: TypeAlias = PyTorchObjectDetector  # pylint: disable=invalid-name

    KERAS_ESTIMATOR_TYPE: TypeAlias = KerasClassifier | KerasEstimator | KerasRegressor  # pylint: disable=invalid-name

    TENSORFLOWV2_ESTIMATOR_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        TensorFlowV2Classifier | TensorFlowV2Estimator | TensorFlowV2FasterRCNN
    )

    ESTIMATOR_TYPE: TypeAlias = (  # pylint: disable=invalid-name
        CLASSIFIER_TYPE
        | REGRESSOR_TYPE
        | OBJECT_DETECTOR_TYPE
        | SPEECH_RECOGNIZER_TYPE
        | PYTORCH_ESTIMATOR_TYPE
        | KERAS_ESTIMATOR_TYPE
        | TENSORFLOWV2_ESTIMATOR_TYPE
    )

    CLONABLE: TypeAlias = (  # pylint: disable=invalid-name
        ScikitlearnClassifier
        | PyTorchClassifier
        | TensorFlowV2Classifier
        | KerasEstimator
        | PyTorchRegressor
        | ScikitlearnRegressor
        | XGBoostClassifier
    )

    ABLATOR_TYPE: TypeAlias = BlockAblator | ColumnAblator  # pylint: disable=invalid-name

    CERTIFIER_TYPE: TypeAlias = PytorchDeepZ  # pylint: disable=invalid-name
    IBP_CERTIFIER_TYPE: TypeAlias = PyTorchIBPClassifier  # pylint: disable=invalid-name


def least_likely_class(x: np.ndarray, classifier: CLASSIFIER_TYPE) -> np.ndarray:
    """
    Compute the least likely class predictions for sample `x`. This strategy for choosing attack targets was used in
    (Kurakin et al., 2016).

    | Paper link: https://arxiv.org/abs/1607.02533

    :param x: A data sample of shape accepted by `classifier`.
    :param classifier: The classifier used for computing predictions.
    :return: Least-likely class predicted by `classifier` for sample `x` in one-hot encoding.
    """
    return to_categorical(np.argmin(classifier.predict(x), axis=1), nb_classes=classifier.nb_classes)


def second_most_likely_class(x: np.ndarray, classifier: CLASSIFIER_TYPE) -> np.ndarray:
    """
    Compute the second most likely class predictions for sample `x`. This strategy can be used for choosing target
    labels for an attack to improve its chances to succeed.

    :param x: A data sample of shape accepted by `classifier`.
    :param classifier: The classifier used for computing predictions.
    :return: Second most likely class predicted by `classifier` for sample `x` in one-hot encoding.
    """
    return to_categorical(
        np.argpartition(classifier.predict(x), -2, axis=1)[:, -2],
        nb_classes=classifier.nb_classes,
    )


def compute_success_array(
    classifier: CLASSIFIER_TYPE,
    x_clean: np.ndarray,
    labels: np.ndarray,
    x_adv: np.ndarray,
    targeted: bool = False,
    batch_size: int = 1,
) -> np.ndarray:
    """
    Compute the success rate of an attack based on clean samples, adversarial samples and targets or correct labels.

    :param classifier: Classifier used for prediction.
    :param x_clean: Original clean samples.
    :param labels: Correct labels of `x_clean` if the attack is untargeted, or target labels of the attack otherwise.
    :param x_adv: Adversarial samples to be evaluated.
    :param targeted: `True` if the attack is targeted. In that case, `labels` are treated as target classes instead of
           correct labels of the clean samples.
    :param batch_size: Batch size.
    :return: Percentage of successful adversarial samples.
    """
    adv_preds = classifier.predict(x_adv, batch_size=batch_size)
    if len(adv_preds.shape) >= 2:
        adv_preds = np.argmax(adv_preds, axis=1)
    else:
        adv_preds = np.round(adv_preds)
    if targeted:
        attack_success = adv_preds == np.argmax(labels, axis=1)
    else:
        preds = classifier.predict(x_clean, batch_size=batch_size)
        if len(preds.shape) >= 2:
            preds = np.argmax(preds, axis=1)
        else:
            preds = np.round(preds)
        attack_success = adv_preds != preds

    return attack_success


def compute_success(
    classifier: CLASSIFIER_TYPE,
    x_clean: np.ndarray,
    labels: np.ndarray,
    x_adv: np.ndarray,
    targeted: bool = False,
    batch_size: int = 1,
) -> float:
    """
    Compute the success rate of an attack based on clean samples, adversarial samples and targets or correct labels.

    :param classifier: Classifier used for prediction.
    :param x_clean: Original clean samples.
    :param labels: Correct labels of `x_clean` if the attack is untargeted, or target labels of the attack otherwise.
    :param x_adv: Adversarial samples to be evaluated.
    :param targeted: `True` if the attack is targeted. In that case, `labels` are treated as target classes instead of
           correct labels of the clean samples.
    :param batch_size: Batch size.
    :return: Percentage of successful adversarial samples.
    """
    attack_success = compute_success_array(classifier, x_clean, labels, x_adv, targeted, batch_size)
    return np.sum(attack_success) / x_adv.shape[0]


def performance_diff(
    model1: CLASSIFIER_TYPE,
    model2: CLASSIFIER_TYPE,
    test_data: np.ndarray,
    test_labels: np.ndarray,
    perf_function: str | Callable = "accuracy",
    **kwargs,
) -> float:
    """
    Calculates the difference in performance between two models on the test_data with a performance function.

    Note: For multi-label classification, f1 scores will use 'micro' averaging unless otherwise specified.

    :param model1: A trained ART classifier.
    :param model2: Another trained ART classifier.
    :param test_data: The data to test both model's performance.
    :param test_labels: The labels to the testing data.
    :param perf_function: The performance metric to be used. One of ['accuracy', 'f1'] or a callable function
           `(true_labels, model_labels[, kwargs]) -> float`.
    :param kwargs: Arguments to add to performance function.
    :return: The difference in performance: performance(model1) - performance(model2).
    :raises `ValueError`: If an unsupported performance function is requested.
    """
    from sklearn.metrics import accuracy_score, f1_score

    model1_labels = model1.predict(test_data)
    model2_labels = model2.predict(test_data)

    if perf_function == "accuracy":
        model1_acc = accuracy_score(test_labels, model1_labels, **kwargs)
        model2_acc = accuracy_score(test_labels, model2_labels, **kwargs)
        return model1_acc - model2_acc

    if perf_function == "f1":
        n_classes = test_labels.shape[1]
        if n_classes > 2 and "average" not in kwargs:
            kwargs["average"] = "micro"
        model1_f1 = f1_score(test_labels, model1_labels, **kwargs)
        model2_f1 = f1_score(test_labels, model2_labels, **kwargs)
        return model1_f1 - model2_f1

    if callable(perf_function):
        return perf_function(test_labels, model1_labels, **kwargs) - perf_function(test_labels, model2_labels, **kwargs)

    raise ValueError(f"Performance function '{perf_function}' not supported")
