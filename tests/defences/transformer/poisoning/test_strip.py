# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2020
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

import logging

import numpy as np
import pytest

from art.defences.transformer.poisoning import STRIP
from art.estimators.classification import TensorFlowV2Classifier
from art.estimators.classification.blackbox import BlackBoxClassifierNeuralNetwork
from tests.utils import ARTTestException

logger = logging.getLogger(__name__)


@pytest.mark.framework_agnostic
def test_strip(art_warning, get_default_mnist_subset, image_dl_estimator):
    try:
        (x_train_mnist, y_train_mnist), (x_test_mnist, _y_test_mnist) = get_default_mnist_subset

        classifier, _ = image_dl_estimator()

        classifier.fit(x_train_mnist, y_train_mnist, nb_epochs=1)
        strip = STRIP(classifier)
        defense_cleanse = strip()
        defense_cleanse.mitigate(x_test_mnist)
        defense_cleanse.predict(x_test_mnist)
        stripped_classifier = strip.get_classifier()
        stripped_classifier._check_params()
        assert isinstance(stripped_classifier, TensorFlowV2Classifier)

    except ARTTestException as e:
        art_warning(e)


@pytest.mark.framework_agnostic
def test_strip_abstains_on_trojaned_inputs(art_warning):
    try:
        nb_classes = 10
        rng = np.random.default_rng(0)

        def predict(x):
            # The first `nb_classes` features encode the class, the last feature is the trigger. A blend of two inputs is
            # predicted as a mix of both classes, unless the trigger is present, which always gives the target class 0.
            probs = x[:, :nb_classes] / np.sum(x[:, :nb_classes], axis=1, keepdims=True)
            probs[x[:, nb_classes] > 0] = np.eye(nb_classes)[0]
            return 0.95 * probs + 0.05 / nb_classes

        def sample(nb_samples):
            x = np.zeros((nb_samples, nb_classes + 1), dtype=np.float32)
            x[np.arange(nb_samples), rng.integers(nb_classes, size=nb_samples)] = 1.0
            return x

        x_clean = sample(50)
        x_trojaned = sample(50)
        x_trojaned[:, nb_classes] = 1.0

        classifier = BlackBoxClassifierNeuralNetwork(predict, (nb_classes + 1,), nb_classes, clip_values=(0, 1))
        np.random.seed(0)
        defence = STRIP(classifier)()
        defence.mitigate(sample(100))

        # STRIP abstains by returning all zeros
        abstained_clean = np.all(defence.predict(x_clean) == 0, axis=1)
        abstained_trojaned = np.all(defence.predict(x_trojaned) == 0, axis=1)

        assert np.all(abstained_trojaned)
        assert np.mean(abstained_clean) < 0.1

    except ARTTestException as e:
        art_warning(e)
