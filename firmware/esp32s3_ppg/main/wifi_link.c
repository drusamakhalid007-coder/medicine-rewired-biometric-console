#include "wifi_link.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"

#include "wifi_secret.h"

#define PI_ADDR "YOUR_PI_LAN_IP"
#define PI_PORT 8765
#define WIFI_READY_BIT BIT0

static const char *TAG = "wifi";
static EventGroupHandle_t s_ready;
static SemaphoreHandle_t s_mu;
static int s_socket = -1;
static int s_joined;
static wifi_line_fn s_on_line;

static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_joined = 0;
        esp_wifi_connect();
    }
    if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        s_joined = 1;
        xEventGroupSetBits(s_ready, WIFI_READY_BIT);
    }
}

static void close_held(void)
{
    if (s_socket >= 0) {
        shutdown(s_socket, SHUT_RDWR);
        close(s_socket);
        s_socket = -1;
    }
}

static void connect_pi(void)
{
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock < 0) {
        return;
    }
    struct timeval bound = {.tv_sec = 0, .tv_usec = 200000};
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &bound, sizeof(bound));
    int nodelay = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    struct sockaddr_in dest = {0};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(PI_PORT);
    inet_pton(AF_INET, PI_ADDR, &dest.sin_addr);
    if (connect(sock, (struct sockaddr *)&dest, sizeof(dest)) != 0) {
        close(sock);
        return;
    }
    int flags = fcntl(sock, F_GETFL, 0);
    if (flags >= 0) {
        fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    }
    if (xSemaphoreTake(s_mu, pdMS_TO_TICKS(1000)) != pdTRUE) {
        close(sock);
        return;
    }
    close_held();
    s_socket = sock;
    xSemaphoreGive(s_mu);
    ESP_LOGI(TAG, "Pi connected");
}

static void link_task(void *arg)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &on_wifi, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &on_wifi, NULL, NULL));

    wifi_config_t wifi = {0};
    strncpy((char *)wifi.sta.ssid, WIFI_SSID, sizeof(wifi.sta.ssid) - 1);
    strncpy((char *)wifi.sta.password, WIFI_PASS, sizeof(wifi.sta.password) - 1);
    wifi.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    wifi.sta.pmf_cfg.capable = true;
    wifi.sta.pmf_cfg.required = false;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_connect());
    ESP_LOGI(TAG, "joining %s", WIFI_SSID);
    xEventGroupWaitBits(s_ready, WIFI_READY_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
    while (1) {
        int sock = -1;
        if (xSemaphoreTake(s_mu, pdMS_TO_TICKS(200)) == pdTRUE) {
            sock = s_socket;
            xSemaphoreGive(s_mu);
        }
        if (sock < 0 && s_joined) {
            connect_pi();
        }
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

static void reader_task(void *arg);

void wifi_link_start(void)
{
    s_ready = xEventGroupCreate();
    s_mu = xSemaphoreCreateMutex();
    xTaskCreate(link_task, "wifi_link", 6144, NULL, 5, NULL);
    xTaskCreate(reader_task, "wifi_read", 4096, NULL, 4, NULL);
}

static void reader_task(void *arg)
{
    char line[80];
    size_t used = 0;
    (void)arg;
    while (1) {
        uint8_t buf[64];
        int count = 0;
        if (s_mu != NULL && xSemaphoreTake(s_mu, pdMS_TO_TICKS(20)) == pdTRUE) {
            if (s_socket >= 0) {
                int got = recv(s_socket, buf, sizeof(buf), 0);
                if (got > 0) {
                    count = got;
                } else if (got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                    close_held();
                }
            }
            xSemaphoreGive(s_mu);
        }
        for (int i = 0; i < count; i++) {
            char ch = (char)buf[i];
            if (ch == '\n') {
                line[used] = '\0';
                if (used > 0 && s_on_line != NULL) {
                    s_on_line(line);
                }
                used = 0;
            } else if (ch != '\r' && used + 1 < sizeof(line)) {
                line[used++] = ch;
            }
        }
        if (count == 0) {
            vTaskDelay(pdMS_TO_TICKS(20));
        }
    }
}

void wifi_link_on_line(wifi_line_fn fn)
{
    s_on_line = fn;
}

void wifi_link_send(const char *data, size_t length)
{
    if (s_mu == NULL || length == 0) {
        return;
    }
    if (xSemaphoreTake(s_mu, 0) != pdTRUE) {
        return;
    }
    int sock = s_socket;
    if (sock < 0) {
        xSemaphoreGive(s_mu);
        return;
    }
    size_t sent = 0;
    while (sent < length) {
        int wrote = send(sock, data + sent, length - sent, 0);
        if (wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        }
        if (wrote <= 0) {
            close_held();
            break;
        }
        sent += (size_t)wrote;
    }
    xSemaphoreGive(s_mu);
}

int wifi_link_ready(void)
{
    return s_socket >= 0;
}
