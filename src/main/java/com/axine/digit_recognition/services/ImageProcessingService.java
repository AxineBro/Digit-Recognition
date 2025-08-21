package com.axine.digit_recognition.services;

import com.axine.digit_recognition.models.NeuralNetworkModel;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.HashMap;
import java.util.Map;

@Service
public class ImageProcessingService {
    private static final Logger log = LoggerFactory.getLogger(ImageProcessingService.class);

    @Autowired
    private NeuralNetworkModel neuralNetworkModel;

    public Map<String, Object> processImage(MultipartFile file) throws Exception {
        log.info("Начало обработки изображения...");
        if (file.isEmpty()) {
            log.error("Файл пустой");
            throw new IllegalArgumentException("Файл пустой");
        }

        log.info("Чтение изображения...");
        BufferedImage originalImage;
        try {
            originalImage = ImageIO.read(file.getInputStream());
            if (originalImage == null) {
                log.error("Не удалось прочитать изображение");
                throw new IllegalArgumentException("Не удалось прочитать изображение");
            }
            File outputFile = new File("debug_original.png");
            ImageIO.write(originalImage, "png", outputFile);
            log.info("Оригинальное изображение сохранено в debug_original.png");
        } catch (Exception e) {
            log.error("Ошибка при чтении изображения: {}", e.getMessage());
            throw e;
        }

        log.info("Преобразование в чёрно-белое изображение...");
        int width = originalImage.getWidth();
        int height = originalImage.getHeight();
        BufferedImage grayImage = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        grayImage.getGraphics().drawImage(originalImage, 0, 0, null);

        log.info("Масштабирование изображения...");
        BufferedImage resizedImage = new BufferedImage(28, 28, BufferedImage.TYPE_BYTE_GRAY);
        resizedImage.getGraphics().drawImage(grayImage.getScaledInstance(28, 28, java.awt.Image.SCALE_AREA_AVERAGING), 0, 0, null);

        File resizedFile = new File("debug_resized.png");
        ImageIO.write(resizedImage, "png", resizedFile);
        log.info("Масштабированное изображение сохранено в debug_resized.png");

        log.info("Преобразование в INDArray...");
        double[] pixels = new double[28 * 28];
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                int rgb = resizedImage.getRGB(x, y);
                int gray = (rgb >> 16) & 0xFF;
                pixels[y * 28 + x] = gray > 128 ? 1.0 : 0.0;
            }
        }
        INDArray input = Nd4j.create(pixels, new int[]{1, 1, 28, 28});

        log.info("Запуск предсказания...");
        double[] probabilities;
        double[] weights;
        try {
            probabilities = neuralNetworkModel.predict(input);
            weights = neuralNetworkModel.getInputHiddenWeights();
        } catch (Exception e) {
            log.error("Ошибка при предсказании: {}", e.getMessage());
            throw e;
        }

        log.info("Формирование ответа...");
        Map<String, Object> result = new HashMap<>();
        Map<String, Double> probsMap = new HashMap<>();
        for (int i = 0; i < 10; i++) {
            probsMap.put(String.valueOf(i), probabilities[i]);
        }
        result.put("probabilities", probsMap);
        result.put("weights", weights);
        return result;
    }
}