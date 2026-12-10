#pragma once

#include <stdint.h>

/* Bluetooth Low Energy notify. The ESP32-S3 has this radio, not classic serial. */
typedef void (*ble_bytes_fn)(const uint8_t *data, size_t length);

void ble_link_start(void);
void ble_link_on_bytes(ble_bytes_fn fn);
int ble_link_send(uint32_t seq, uint64_t t_us, uint16_t green, uint32_t word0, uint32_t word1);
int ble_link_send_text(const char *text, size_t length);
int ble_link_ready(void);
