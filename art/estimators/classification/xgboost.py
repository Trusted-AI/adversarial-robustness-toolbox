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
This module implements the classifier `XGBoostClassifier` for XGBoost models.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

import art.config as config  # noqa: PLR0402
from art.estimators.classification.classifier import ClassifierDecisionTree
from art.utils import to_categorical

if TYPE_CHECKING:

    import xgboost

    from art.defences.postprocessor import Postprocessor
    from art.defences.preprocessor import Preprocessor
    from art.metrics.verification_decisions_trees import LeafNode, Tree
    from art.utils import CLIP_VALUES_TYPE, PREPROCESSING_TYPE

logger = logging.getLogger(__name__)


class XGBoostClassifier(ClassifierDecisionTree):
    """
    Class for importing XGBoost models.
    """

    estimator_params = ClassifierDecisionTree.estimator_params + [
        "nb_features",
    ]

    def __init__(
        self,
        model: xgboost.Booster | xgboost.XGBClassifier | None = None,
        clip_values: CLIP_VALUES_TYPE | None = None,
        preprocessing_defences: Preprocessor | list[Preprocessor] | None = None,
        postprocessing_defences: Postprocessor | list[Postprocessor] | None = None,
        preprocessing: PREPROCESSING_TYPE = (0.0, 1.0),
        nb_features: int | None = None,
        nb_classes: int | None = None,
    ) -> None:
        """
        Create a `Classifier` instance from a XGBoost model.

        :param model: XGBoost model.
        :param clip_values: Tuple of the form `(min, max)` representing the minimum and maximum values allowed
               for features.
        :param preprocessing_defences: Preprocessing defence(s) to be applied by the classifier.
        :param postprocessing_defences: Postprocessing defence(s) to be applied by the classifier.
        :param preprocessing: Tuple of the form `(subtrahend, divisor)` of floats or `np.ndarray` of values to be
               used for data preprocessing. The first value will be subtracted from the input. The input will then
               be divided by the second one.
        :param nb_features: The number of features in the training data. Only used if it cannot be extracted from
                             model.
        :param nb_classes: The number of classes in the training data. Only used if it cannot be extracted from model.
        """
        from xgboost import Booster, XGBClassifier

        if not isinstance(model, Booster) and not isinstance(model, XGBClassifier):
            raise TypeError("Model must be of type xgboost.Booster or xgboost.XGBClassifier.")

        super().__init__(
            model=model,
            clip_values=clip_values,
            preprocessing_defences=preprocessing_defences,
            postprocessing_defences=postprocessing_defences,
            preprocessing=preprocessing,
        )
        self._input_shape = (nb_features,)
        _nb_classes = self._get_nb_classes(nb_classes)
        if _nb_classes is not None:
            self._nb_classes = _nb_classes

    @property
    def input_shape(self) -> tuple[int, ...]:
        """
        Return the shape of one input sample.

        :return: Shape of one input sample.
        """
        return self._input_shape  # type: ignore

    @property
    def nb_features(self) -> int:
        """
        Return the number of features.

        :return: The number of features.
        """
        return self._input_shape[0]  # type: ignore

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """
        Fit the classifier on the training set `(x, y)`. Only supported for models of type XGBClassifier.

        :param x: Training data.
        :param y: Target values (class labels) one-hot-encoded of shape (nb_samples, nb_classes).
        :param kwargs: Dictionary of framework-specific arguments. These should be parameters supported by the
                       `fit` function in `xgboost.XGBClassifier` and will be passed to this function as such.
        :raises `NotImplementedException`: This method is not supported for Booster objects.
        """
        import xgboost

        if isinstance(self._model, xgboost.XGBClassifier):
            self._model.fit(x, y, **kwargs)
            _nb_classes = self._get_nb_classes(self._nb_classes)
            if _nb_classes is not None:
                self._nb_classes = _nb_classes
        else:
            raise NotImplementedError

    def predict(self, x: np.ndarray, **kwargs) -> np.ndarray:
        """
        Perform prediction for a batch of inputs.

        :param x: Input samples.
        :return: Array of predictions of shape `(nb_inputs, nb_classes)`.
        """
        import xgboost

        # Apply preprocessing
        x_preprocessed, _ = self._apply_preprocessing(x, y=None, fit=False)

        if isinstance(self._model, xgboost.Booster):
            train_data = xgboost.DMatrix(x_preprocessed, label=None)
            y_prediction = self._model.predict(train_data)
            if len(y_prediction.shape) == 1:
                y_prediction = to_categorical(labels=y_prediction, nb_classes=self.nb_classes)
        elif isinstance(self._model, xgboost.XGBClassifier):
            y_prediction = self._model.predict_proba(x_preprocessed)
        else:
            raise TypeError("Type of model not recognized.")

        # Apply postprocessing
        y_prediction = self._apply_postprocessing(preds=y_prediction, fit=False)

        return y_prediction

    def clone_for_refitting(
        self,
    ) -> XGBoostClassifier:
        """
        Create a copy of the estimator that can be refit from scratch. Only supported for models of type XGBClassifier.

        :return: new estimator.
        :raises `NotImplementedError`: This method is not supported for Booster objects.
        """
        import xgboost

        if isinstance(self._model, xgboost.XGBClassifier):
            params = self.get_params()
            del params["model"]
            internal_params = self._model.get_params()
            new_classifier = xgboost.XGBClassifier()
            new_classifier.set_params(**internal_params)
            new_estimator = XGBoostClassifier(new_classifier)
            new_estimator.set_params(**params)
            return new_estimator

        raise NotImplementedError

    def _get_nb_classes(self, nb_classes: int | None) -> int | None:
        """
        Return the number of output classes.

        :return: Number of classes in the data.
        """
        from xgboost import Booster, XGBClassifier

        try:
            if isinstance(self._model, Booster):
                return int(len(self._model.get_dump(dump_format="json")) / self._model.n_estimators)  # type: ignore
            if isinstance(self._model, XGBClassifier):
                return self._model.n_classes_
        except AttributeError:
            # Attribute n_classes_ not found, will return default nb_classes value
            pass

        if nb_classes is not None:
            return nb_classes
        return None

    def save(self, filename: str, path: str | None = None) -> None:
        """
        Save a model to file in the format specific to the backend framework.

        :param filename: Name of the file where to store the model.
        :param path: Path of the folder where to store the model. If no path is specified, the model will be stored in
                     the default data location of the library `ART_DATA_PATH`.
        """
        if path is None:
            full_path = os.path.join(config.ART_DATA_PATH, filename)
        else:
            full_path = os.path.join(path, filename)
        folder = os.path.split(full_path)[0]
        if not os.path.exists(folder):  # pragma: no cover
            os.makedirs(folder)

        with open(full_path + ".pickle", "wb") as file_pickle:
            pickle.dump(self._model, file=file_pickle)

    def get_trees(self) -> list[Tree]:
        """
        Get the decision trees. The base score of the model is included in the leaf values of the first tree of each
        class.

        :return: A list of decision trees.
        """
        from xgboost import DMatrix

        from art.metrics.verification_decisions_trees import Box, Tree

        booster = self._model.get_booster()
        # Models trained with early stopping only use the trees up to the best iteration
        best_iteration = getattr(self._model, "best_iteration", None)
        if best_iteration is not None:
            booster = booster[: best_iteration + 1]
        booster_dump = booster.get_dump(dump_format="json")

        # The score to which each tree belongs, and the weights of the trees of `dart` boosters
        gradient_booster = json.loads(booster.save_raw(raw_format="json"))["learner"]["gradient_booster"]
        tree_model = gradient_booster.get("gbtree", gradient_booster)["model"]
        tree_scores = tree_model["tree_info"]
        tree_weights = gradient_booster.get("weight_drop") or tree_model.get("weight_drop") or [1.0] * len(tree_scores)

        # The base score is the difference between the raw prediction of a sample and the values of its leaves
        sample = DMatrix(
            np.zeros((1, booster.num_features()), dtype=np.float32),
            feature_names=booster.feature_names,
            feature_types=booster.feature_types,
        )
        base_scores = booster.predict(sample, output_margin=True).reshape(-1).astype(float)
        sample_leaves = booster.predict(sample, pred_leaf=True).reshape(-1).astype(int)
        trees = []

        for i_tree, tree_dump in enumerate(booster_dump):
            box = Box()
            i_score = tree_scores[i_tree]
            class_label = -1 if len(base_scores) == 1 else i_score  # binary classifiers have a single score

            tree_json = json.loads(tree_dump)
            leaf_nodes = self._get_leaf_nodes(tree_json, i_tree, class_label, box)
            for leaf_node in leaf_nodes:
                leaf_node.value *= tree_weights[i_tree]
                if leaf_node.node_id == sample_leaves[i_tree]:
                    base_scores[i_score] -= leaf_node.value
            trees.append(Tree(class_id=class_label, leaf_nodes=leaf_nodes))

        for i_score, base_score in enumerate(base_scores):
            for leaf_node in trees[tree_scores.index(i_score)].leaf_nodes:
                leaf_node.value += base_score

        return trees

    def _get_leaf_nodes(self, node, i_tree, class_label, box) -> list[LeafNode]:
        from art.metrics.verification_decisions_trees import Box, Interval, LeafNode

        leaf_nodes: list[LeafNode] = []

        if "children" in node:
            if node["children"][0]["nodeid"] == node["yes"] and node["children"][1]["nodeid"] == node["no"]:
                node_left = node["children"][0]
                node_right = node["children"][1]
            elif node["children"][1]["nodeid"] == node["yes"] and node["children"][0]["nodeid"] == node["no"]:
                node_left = node["children"][1]
                node_right = node["children"][0]
            else:
                raise ValueError

            box_left = deepcopy(box)
            box_right = deepcopy(box)

            feature = int(node["split"][1:])
            box_split_left = Box(intervals={feature: Interval(-np.inf, node["split_condition"])})
            box_split_right = Box(intervals={feature: Interval(node["split_condition"], np.inf)})

            if box.intervals:
                box_left.intersect_with_box(box_split_left)
                box_right.intersect_with_box(box_split_right)
            else:
                box_left = box_split_left
                box_right = box_split_right

            leaf_nodes += self._get_leaf_nodes(node_left, i_tree, class_label, box_left)
            leaf_nodes += self._get_leaf_nodes(node_right, i_tree, class_label, box_right)

        if "leaf" in node:
            leaf_nodes.append(
                LeafNode(
                    tree_id=i_tree,
                    class_label=class_label,
                    node_id=node["nodeid"],
                    box=box,
                    value=node["leaf"],
                )
            )

        return leaf_nodes
