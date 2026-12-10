#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#define MAX30102_I2C_ADDR 0x57
#define MAX30102_PART_ID  0x15

typedef struct {
    uint32_t red;
    uint32_t ir;
} max30102_sample_t;

esp_err_t max30102_init(int sda_gpio, int scl_gpio);
bool max30102_present(void);
esp_err_t max30102_read_batch(max30102_sample_t *samples, int capacity, int *count);
