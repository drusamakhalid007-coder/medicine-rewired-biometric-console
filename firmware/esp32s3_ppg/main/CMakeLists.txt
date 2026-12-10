idf_component_register(SRCS "main.c" "max30102.c" "wifi_link.c" "ble_link.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_adc esp_driver_gpio esp_driver_i2c esp_timer
                                     nvs_flash esp_wifi esp_event esp_netif bt)
