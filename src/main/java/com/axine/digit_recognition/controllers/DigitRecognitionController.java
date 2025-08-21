package com.axine.digit_recognition.controllers;

import com.axine.digit_recognition.services.ImageProcessingService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class DigitRecognitionController {
    private static final Logger log = LoggerFactory.getLogger(DigitRecognitionController.class);

    @Autowired
    private ImageProcessingService imageProcessingService;

    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(@RequestParam("image") MultipartFile file) {
        try {
            Map<String, Object> result = imageProcessingService.processImage(file);
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            log.error("Ошибка в /api/predict: {}", e.getMessage());
            Map<String, Object> errorResponse = new HashMap<>();
            errorResponse.put("error", "Ошибка обработки изображения: " + e.getMessage());
            return ResponseEntity.status(500).body(errorResponse);
        }
    }
}