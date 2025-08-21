package com.axine.digit_recognition.models;

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;
import java.io.File;

@Component
public class NeuralNetworkModel {
    private MultiLayerNetwork model;

    @PostConstruct
    public void init() throws Exception {
        File modelFile = new File("src/main/resources/models/mnist_model.zip");
        if (!modelFile.exists()) {
            throw new IllegalStateException("Модель не найдена: " + modelFile.getAbsolutePath());
        }
        model = ModelSerializer.restoreMultiLayerNetwork(modelFile);
    }

    public double[] predict(INDArray input) {
        INDArray output = model.output(input);
        return output.toDoubleVector();
    }

    public double[] getInputHiddenWeights() {
        INDArray weights = model.getLayer(0).getParam("W");
        double[] avgWeights = new double[20];

        for (int i = 0; i < 20; i++) {
            INDArray filter = weights.get(
                    org.nd4j.linalg.indexing.NDArrayIndex.point(i),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()
            );
            avgWeights[i] = filter.dup().norm1Number().doubleValue() / filter.length();
        }
        return avgWeights;
    }
}