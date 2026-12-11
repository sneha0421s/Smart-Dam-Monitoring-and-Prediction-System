
#ifndef RANDOM_FOREST_PREDICTOR_H
#define RANDOM_FOREST_PREDICTOR_H

#include <Arduino.h>
#include <pgmspace.h>
#include "random_forest_model.h"

float predictRandomForest(float input[4]) {

    float total_prediction = 0.0f;

    for (int t = 0; t < RF_TREE_COUNT; t++) {

        int node = pgm_read_word(&rf_tree_roots[t]);

        while (true) {

            int16_t left = (int16_t)pgm_read_word(&rf_left[node]);
            int16_t right = (int16_t)pgm_read_word(&rf_right[node]);

            // Leaf node
            if (left == -1 && right == -1) {

                total_prediction += pgm_read_float(&rf_value[node]);
                break;
            }

            int8_t feature = (int8_t)pgm_read_byte(&rf_feature[node]);

            float threshold = pgm_read_float(&rf_threshold[node]);

            if (input[feature] <= threshold) {
                node = left;
            } else {
                node = right;
            }
        }
    }

    return total_prediction / RF_TREE_COUNT;
}

#endif
