#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ble_link.h"
#include "max30102.h"
#include "wifi_link.h"

#include "driver/gpio.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#define PIN_GREEN_ADC ADC_CHANNEL_3
#define PIN_SDA       8
#define PIN_SCL       9
#define PIN_INT       5
#define SAMPLE_MS     10
#define FIFO_STEP_US  20000

static const char *TAG = "ppg";

typedef struct {
    uint32_t seq;
    uint64_t t_us;
    uint16_t green;
    uint32_t word0;
    uint32_t word1;
    uint8_t optical;
} sample_t;

static QueueHandle_t s_wifi_q;
static QueueHandle_t s_ble_q;
static QueueHandle_t s_cmd_q;
static volatile uint32_t s_seq;
static volatile uint32_t s_wifi_drop;
static volatile uint32_t s_ble_drop;

static int read_green_mv(adc_oneshot_unit_handle_t adc, adc_cali_handle_t cali, bool calibrated)
{
    int raw = 0;
    int mv = 0;
    ESP_ERROR_CHECK(adc_oneshot_read(adc, PIN_GREEN_ADC, &raw));
    if (!calibrated) {
        return raw;
    }
    ESP_ERROR_CHECK(adc_cali_raw_to_voltage(cali, raw, &mv));
    return mv;
}

static bool calibrate_adc(adc_cali_handle_t *handle)
{
    adc_cali_curve_fitting_config_t config = {
        .unit_id = ADC_UNIT_1,
        .chan = PIN_GREEN_ADC,
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    return adc_cali_create_scheme_curve_fitting(&config, handle) == ESP_OK;
}

static void publish(int64_t t_us, int green, int optical, uint32_t word0, uint32_t word1)
{
    sample_t sample = {
        .seq = s_seq++,
        .t_us = (uint64_t)t_us,
        .green = (uint16_t)(green < 0 ? 0 : (green > 65535 ? 65535 : green)),
        .word0 = optical ? word0 : 0xffffffffu,
        .word1 = optical ? word1 : 0xffffffffu,
        .optical = (uint8_t)(optical ? 1 : 0),
    };
    if (xQueueSend(s_wifi_q, &sample, 0) != pdTRUE) {
        s_wifi_drop++;
    }
    if (xQueueSend(s_ble_q, &sample, 0) != pdTRUE) {
        s_ble_drop++;
    }
}

static void reply_mark(long id)
{
    char ack[24];
    int length = snprintf(ack, sizeof(ack), "A,%ld,ok,%" PRIu32 "\n", id, s_seq);
    if (length > 0 && length < (int)sizeof(ack)) {
        wifi_link_send(ack, (size_t)length);
        ble_link_send_text(ack, (size_t)length);
    }
}

static void handle_command(const char *line)
{
    char *end = NULL;
    long id;
    if (strncmp(line, "C,", 2) != 0) {
        return;
    }
    id = strtol(line + 2, &end, 10);
    if (end == NULL || *end != ',' || strcmp(end + 1, "mark") != 0 || id < 0 || id > 999) {
        return;
    }
    reply_mark(id);
}

static void queue_command(const char *line)
{
    char copy[64];
    if (s_cmd_q == NULL || line == NULL) {
        return;
    }
    snprintf(copy, sizeof(copy), "%s", line);
    xQueueSend(s_cmd_q, copy, 0);
}

static void on_wifi_line(const char *line)
{
    queue_command(line);
}

static void on_ble_bytes(const uint8_t *data, size_t length)
{
    static char line[64];
    static size_t used;
    for (size_t i = 0; i < length; i++) {
        char ch = (char)data[i];
        if (ch == '\n') {
            line[used] = '\0';
            if (used > 0) {
                queue_command(line);
            }
            used = 0;
        } else if (ch != '\r' && used + 1 < sizeof(line)) {
            line[used++] = ch;
        }
    }
}

static void command_task(void *arg)
{
    char line[64];
    (void)arg;
    while (1) {
        if (xQueueReceive(s_cmd_q, line, portMAX_DELAY) == pdTRUE) {
            handle_command(line);
        }
    }
}

static void wifi_pump(void *arg)
{
    sample_t sample;
    char line[96];
    (void)arg;
    while (1) {
        if (xQueueReceive(s_wifi_q, &sample, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        int length = sample.optical
            ? snprintf(line, sizeof(line), "P,%" PRIu32 ",%" PRIu64 ",%u,%" PRIu32 ",%" PRIu32 "\n",
                       sample.seq, sample.t_us, sample.green, sample.word0, sample.word1)
            : snprintf(line, sizeof(line), "P,%" PRIu32 ",%" PRIu64 ",%u\n",
                       sample.seq, sample.t_us, sample.green);
        if (length > 0) {
            wifi_link_send(line, (size_t)length);
        }
    }
}

static void ble_pump(void *arg)
{
    sample_t sample;
    (void)arg;
    while (1) {
        if (xQueueReceive(s_ble_q, &sample, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (ble_link_send(sample.seq, sample.t_us, sample.green, sample.word0, sample.word1) != 0) {
            vTaskDelay(pdMS_TO_TICKS(15));
        }
    }
}

static void status_task(void *arg)
{
    (void)arg;
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        ESP_LOGI(TAG, "seq %" PRIu32 " wifi %s drops %" PRIu32 " ble %s drops %" PRIu32,
                 s_seq, wifi_link_ready() ? "up" : "down", s_wifi_drop,
                 ble_link_ready() ? "up" : "down", s_ble_drop);
    }
}

void app_main(void)
{
    gpio_config_t intr = {
        .pin_bit_mask = 1ULL << PIN_INT,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    adc_oneshot_unit_handle_t adc;
    adc_oneshot_unit_init_cfg_t unit = {.unit_id = ADC_UNIT_1};
    adc_oneshot_chan_cfg_t chan = {
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    adc_cali_handle_t cali = NULL;
    bool calibrated;
    esp_err_t nvs;
    esp_err_t max_err;
    int64_t next_t = 0;

    ESP_ERROR_CHECK(gpio_config(&intr));
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&unit, &adc));
    ESP_ERROR_CHECK(adc_oneshot_config_channel(adc, PIN_GREEN_ADC, &chan));
    calibrated = calibrate_adc(&cali);

    nvs = nvs_flash_init();
    if (nvs == ESP_ERR_NVS_NO_FREE_PAGES || nvs == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        nvs = nvs_flash_init();
    }
    ESP_ERROR_CHECK(nvs);
    s_wifi_q = xQueueCreate(128, sizeof(sample_t));
    s_ble_q = xQueueCreate(128, sizeof(sample_t));
    s_cmd_q = xQueueCreate(8, 64);
    wifi_link_on_line(on_wifi_line);
    ble_link_on_bytes(on_ble_bytes);
    wifi_link_start();
    ble_link_start();
    xTaskCreate(wifi_pump, "wifi_pump", 4096, NULL, 4, NULL);
    xTaskCreate(ble_pump, "ble_pump", 4096, NULL, 4, NULL);
    xTaskCreate(command_task, "cmd", 3072, NULL, 5, NULL);
    xTaskCreate(status_task, "ppg_status", 3072, NULL, 2, NULL);

    max_err = max30102_init(PIN_SDA, PIN_SCL);
    ESP_LOGI(TAG, "MAX30102 %s", max_err == ESP_OK ? "part id 0x15" : "not found");
    ESP_LOGI(TAG, "green %s on GPIO4; Wi-Fi and Bluetooth carry the same samples",
             calibrated ? "millivolts" : "raw adc");

    TickType_t last = xTaskGetTickCount();
    max30102_sample_t batch[8];
    while (1) {
        vTaskDelayUntil(&last, pdMS_TO_TICKS(SAMPLE_MS));
        if (!max30102_present()) {
            static int retry = 0;
            int green_only = read_green_mv(adc, cali, calibrated);
            printf("S,%d\n", green_only);
            fflush(stdout);
            publish(esp_timer_get_time(), green_only, 0, 0, 0);
            if (++retry >= 50) {
                retry = 0;
                if (max30102_init(PIN_SDA, PIN_SCL) == ESP_OK) {
                    ESP_LOGI(TAG, "MAX30102 recovered, part id 0x15");
                }
            }
            continue;
        }
        int count = 0;
        if (max30102_read_batch(batch, 8, &count) != ESP_OK || count <= 0) {
            continue;
        }
        int64_t now = esp_timer_get_time();
        int64_t start = now - (int64_t)(count - 1) * FIFO_STEP_US;
        if (start < next_t) {
            start = next_t;
        }
        for (int i = 0; i < count; i++) {
            int green = read_green_mv(adc, cali, calibrated);
            int64_t t_us = start + (int64_t)i * FIFO_STEP_US;
            /* Same FIFO order the host already swaps: second word is red. */
            printf("S,%d,%" PRIu32 ",%" PRIu32 ",%" PRId64 "\n",
                   green, batch[i].red, batch[i].ir, t_us);
            publish(t_us, green, 1, batch[i].red, batch[i].ir);
        }
        fflush(stdout);
        next_t = start + (int64_t)count * FIFO_STEP_US;
    }
}
