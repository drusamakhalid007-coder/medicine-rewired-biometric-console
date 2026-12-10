#include "max30102.h"

#include "driver/i2c_master.h"
#include "esp_check.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define REG_INTR_STATUS_1 0x00
#define REG_INTR_STATUS_2 0x01
#define REG_INTR_ENABLE_1 0x02
#define REG_FIFO_WR_PTR   0x04
#define REG_OVF_COUNTER   0x05
#define REG_FIFO_RD_PTR   0x06
#define REG_FIFO_DATA     0x07
#define REG_FIFO_CONFIG   0x08
#define REG_MODE_CONFIG   0x09
#define REG_SPO2_CONFIG   0x0A
#define REG_LED1_PA       0x0C
#define REG_LED2_PA       0x0D
#define REG_PART_ID       0xFF

/* 200 samples/s averaged by 4 -> 50 samples/s of red + IR on the wire. */
#define FIFO_CONFIG_VALUE 0x40
#define SPO2_CONFIG_VALUE 0x2B
/* 0.2 mA per step. 0x32 is 10 mA, still below the 18-bit ceiling seen at 6 mA. */
#define LED_CURRENT       0x32

static i2c_master_dev_handle_t s_dev;
static bool s_present;

static esp_err_t write_reg(uint8_t reg, uint8_t value)
{
    uint8_t buf[2] = {reg, value};
    return i2c_master_transmit(s_dev, buf, sizeof(buf), 100);
}

static esp_err_t read_reg(uint8_t reg, uint8_t *value, size_t len)
{
    return i2c_master_transmit_receive(s_dev, &reg, 1, value, len, 100);
}

static uint32_t unpack18(const uint8_t *b)
{
    return (((uint32_t)b[0] << 16) | ((uint32_t)b[1] << 8) | b[2]) & 0x3FFFF;
}

static esp_err_t start_sampling(void)
{
    uint8_t part = 0;
    esp_err_t err = read_reg(REG_PART_ID, &part, 1);
    if (err != ESP_OK || part != MAX30102_PART_ID) {
        s_present = false;
        return ESP_ERR_NOT_FOUND;
    }

    ESP_RETURN_ON_ERROR(write_reg(REG_MODE_CONFIG, 0x40), "max30102", "reset");
    for (int i = 0; i < 10; i++) {
        vTaskDelay(pdMS_TO_TICKS(10));
        uint8_t mode = 0x40;
        if (read_reg(REG_MODE_CONFIG, &mode, 1) == ESP_OK && (mode & 0x40) == 0) {
            break;
        }
    }
    ESP_RETURN_ON_ERROR(write_reg(REG_FIFO_CONFIG, FIFO_CONFIG_VALUE), "max30102", "fifo");
    ESP_RETURN_ON_ERROR(write_reg(REG_SPO2_CONFIG, SPO2_CONFIG_VALUE), "max30102", "spo2");
    ESP_RETURN_ON_ERROR(write_reg(REG_LED1_PA, LED_CURRENT), "max30102", "red led");
    ESP_RETURN_ON_ERROR(write_reg(REG_LED2_PA, LED_CURRENT), "max30102", "ir led");
    ESP_RETURN_ON_ERROR(write_reg(REG_INTR_ENABLE_1, 0x40), "max30102", "intr");
    ESP_RETURN_ON_ERROR(write_reg(REG_FIFO_WR_PTR, 0x00), "max30102", "wr");
    ESP_RETURN_ON_ERROR(write_reg(REG_OVF_COUNTER, 0x00), "max30102", "ovf");
    ESP_RETURN_ON_ERROR(write_reg(REG_FIFO_RD_PTR, 0x00), "max30102", "rd");
    uint8_t scratch[2];
    read_reg(REG_INTR_STATUS_1, scratch, 2);

    err = write_reg(REG_MODE_CONFIG, 0x03);
    if (err != ESP_OK) {
        s_present = false;
        return err;
    }
    s_present = true;
    return ESP_OK;
}

esp_err_t max30102_init(int sda_gpio, int scl_gpio)
{
    if (s_dev == NULL) {
        i2c_master_bus_config_t bus_config = {
            .i2c_port = I2C_NUM_0,
            .sda_io_num = sda_gpio,
            .scl_io_num = scl_gpio,
            .clk_source = I2C_CLK_SRC_DEFAULT,
            .glitch_ignore_cnt = 7,
            .flags.enable_internal_pullup = true,
        };
        i2c_master_bus_handle_t bus = NULL;
        ESP_RETURN_ON_ERROR(i2c_new_master_bus(&bus_config, &bus), "max30102", "i2c bus");

        i2c_device_config_t dev_config = {
            .dev_addr_length = I2C_ADDR_BIT_LEN_7,
            .device_address = MAX30102_I2C_ADDR,
            .scl_speed_hz = 100000,
        };
        ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(bus, &dev_config, &s_dev), "max30102", "i2c device");
    }
    return start_sampling();
}

bool max30102_present(void)
{
    return s_present;
}

esp_err_t max30102_read_batch(max30102_sample_t *samples, int capacity, int *count)
{
    *count = 0;
    if (!s_present) {
        return ESP_ERR_INVALID_STATE;
    }

    uint8_t ptrs[2];
    if (read_reg(REG_FIFO_WR_PTR, ptrs, 1) != ESP_OK || read_reg(REG_FIFO_RD_PTR, ptrs + 1, 1) != ESP_OK) {
        s_present = false;
        return ESP_FAIL;
    }
    int available = (int)((ptrs[0] - ptrs[1]) & 0x1F);
    if (available <= 0) {
        return ESP_OK;
    }
    if (available > capacity) {
        available = capacity;
    }

    for (int i = 0; i < available; i++) {
        uint8_t raw[6];
        if (read_reg(REG_FIFO_DATA, raw, sizeof(raw)) != ESP_OK) {
            s_present = false;
            return ESP_FAIL;
        }
        samples[i].red = unpack18(raw);
        samples[i].ir = unpack18(raw + 3);
        *count += 1;
    }
    return ESP_OK;
}
