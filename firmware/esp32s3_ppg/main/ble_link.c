#include "ble_link.h"

#include <string.h>

#include "esp_log.h"
#include "host/ble_hs.h"
#include "host/ble_hs_mbuf.h"
#include "host/ble_uuid.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"

/* Nordic UART TX, little-endian. The Pi subscribes to this notify characteristic. */
static const ble_uuid128_t s_svc_uuid =
    BLE_UUID128_INIT(0x9e, 0xca, 0xdc, 0x24, 0x0e, 0xe5, 0xa9, 0xe0,
                     0x93, 0xf3, 0xa3, 0xb5, 0x01, 0x00, 0x40, 0x6e);
static const ble_uuid128_t s_tx_uuid =
    BLE_UUID128_INIT(0x9e, 0xca, 0xdc, 0x24, 0x0e, 0xe5, 0xa9, 0xe0,
                     0x93, 0xf3, 0xa3, 0xb5, 0x03, 0x00, 0x40, 0x6e);
static const ble_uuid128_t s_rx_uuid =
    BLE_UUID128_INIT(0x9e, 0xca, 0xdc, 0x24, 0x0e, 0xe5, 0xa9, 0xe0,
                     0x93, 0xf3, 0xa3, 0xb5, 0x02, 0x00, 0x40, 0x6e);

static const char *TAG = "ble";
static uint8_t s_own_addr_type;
static uint16_t s_tx_handle;
static uint16_t s_rx_handle;
static uint16_t s_conn = BLE_HS_CONN_HANDLE_NONE;
static volatile int s_notify;
static uint8_t s_last[20];
static ble_bytes_fn s_on_bytes;

static int gap_event(struct ble_gap_event *event, void *arg);
static void advertise(void);

static int access_cb(uint16_t conn_handle, uint16_t attr_handle,
                     struct ble_gatt_access_ctxt *ctxt, void *arg)
{
    (void)conn_handle;
    (void)arg;
    if (ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR && attr_handle == s_tx_handle) {
        int rc = os_mbuf_append(ctxt->om, s_last, sizeof(s_last));
        return rc == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }
    if (ctxt->op == BLE_GATT_ACCESS_OP_WRITE_CHR && attr_handle == s_rx_handle) {
        uint8_t tmp[48];
        uint16_t len = 0;
        int rc = ble_hs_mbuf_to_flat(ctxt->om, tmp, sizeof(tmp), &len);
        if (rc != 0) {
            return BLE_ATT_ERR_UNLIKELY;
        }
        if (s_on_bytes != NULL && len > 0) {
            s_on_bytes(tmp, len);
        }
        return 0;
    }
    return BLE_ATT_ERR_UNLIKELY;
}

static const struct ble_gatt_svc_def s_svcs[] = {
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &s_svc_uuid.u,
        .characteristics = (struct ble_gatt_chr_def[]){
            {
                .uuid = &s_tx_uuid.u,
                .access_cb = access_cb,
                .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY,
                .val_handle = &s_tx_handle,
            },
            {
                .uuid = &s_rx_uuid.u,
                .access_cb = access_cb,
                .flags = BLE_GATT_CHR_F_WRITE | BLE_GATT_CHR_F_WRITE_NO_RSP,
                .val_handle = &s_rx_handle,
            },
            {0},
        },
    },
    {0},
};

static void advertise(void)
{
    struct ble_hs_adv_fields fields;
    struct ble_gap_adv_params params;
    const char *name = ble_svc_gap_device_name();
    int rc;

    if (ble_gap_adv_active()) {
        return;
    }
    memset(&fields, 0, sizeof(fields));
    fields.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    fields.name = (uint8_t *)name;
    fields.name_len = strlen(name);
    fields.name_is_complete = 1;
    rc = ble_gap_adv_set_fields(&fields);
    if (rc != 0) {
        ESP_LOGE(TAG, "advertisement fields %d", rc);
        return;
    }
    memset(&params, 0, sizeof(params));
    params.conn_mode = BLE_GAP_CONN_MODE_UND;
    params.disc_mode = BLE_GAP_DISC_MODE_GEN;
    rc = ble_gap_adv_start(s_own_addr_type, NULL, BLE_HS_FOREVER, &params, gap_event, NULL);
    if (rc != 0) {
        ESP_LOGE(TAG, "advertise %d", rc);
    }
}

static int gap_event(struct ble_gap_event *event, void *arg)
{
    (void)arg;
    switch (event->type) {
    case BLE_GAP_EVENT_CONNECT:
        if (event->connect.status != 0) {
            advertise();
            break;
        }
        s_conn = event->connect.conn_handle;
        ESP_LOGI(TAG, "central connected");
        break;
    case BLE_GAP_EVENT_DISCONNECT:
        s_notify = 0;
        s_conn = BLE_HS_CONN_HANDLE_NONE;
        ESP_LOGI(TAG, "central disconnected");
        advertise();
        break;
    case BLE_GAP_EVENT_SUBSCRIBE:
        if (event->subscribe.attr_handle == s_tx_handle) {
            s_conn = event->subscribe.conn_handle;
            s_notify = event->subscribe.cur_notify;
            ESP_LOGI(TAG, "notify %s", s_notify ? "on" : "off");
        }
        break;
    case BLE_GAP_EVENT_ADV_COMPLETE:
        advertise();
        break;
    case BLE_GAP_EVENT_MTU:
        ESP_LOGI(TAG, "ATT MTU %u", event->mtu.value);
        break;
    default:
        break;
    }
    return 0;
}

static void on_sync(void)
{
    int rc = ble_hs_util_ensure_addr(0);
    if (rc != 0) {
        ESP_LOGE(TAG, "address %d", rc);
        return;
    }
    rc = ble_hs_id_infer_auto(0, &s_own_addr_type);
    if (rc != 0) {
        ESP_LOGE(TAG, "address type %d", rc);
        return;
    }
    advertise();
}

static void on_reset(int reason)
{
    ESP_LOGE(TAG, "host reset %d", reason);
}

static void host_task(void *param)
{
    (void)param;
    nimble_port_run();
    nimble_port_freertos_deinit();
}

void ble_link_start(void)
{
    int rc;
    ESP_ERROR_CHECK(nimble_port_init());
    ble_hs_cfg.reset_cb = on_reset;
    ble_hs_cfg.sync_cb = on_sync;
    ble_hs_cfg.store_status_cb = ble_store_util_status_rr;
    ble_hs_cfg.sm_bonding = 0;
    ble_hs_cfg.sm_mitm = 0;
    ble_hs_cfg.sm_sc = 0;
    ble_svc_gap_init();
    ble_svc_gatt_init();
    rc = ble_gatts_count_cfg(s_svcs);
    if (rc != 0) {
        ESP_LOGE(TAG, "count %d", rc);
        return;
    }
    rc = ble_gatts_add_svcs(s_svcs);
    if (rc != 0) {
        ESP_LOGE(TAG, "add %d", rc);
        return;
    }
    rc = ble_svc_gap_device_name_set("bio-ppg");
    if (rc != 0) {
        ESP_LOGE(TAG, "name %d", rc);
        return;
    }
    nimble_port_freertos_init(host_task);
}

int ble_link_send(uint32_t seq, uint64_t t_us, uint16_t green, uint32_t word0, uint32_t word1)
{
    uint8_t pkt[20];
    uint32_t t_lo = (uint32_t)t_us;
    uint16_t t_hi = (uint16_t)(t_us >> 32);
    uint16_t conn;
    struct os_mbuf *om;

    if (!s_notify) {
        return 0;
    }
    memcpy(pkt + 0, &seq, 4);
    memcpy(pkt + 4, &t_lo, 4);
    memcpy(pkt + 8, &t_hi, 2);
    memcpy(pkt + 10, &green, 2);
    memcpy(pkt + 12, &word0, 4);
    memcpy(pkt + 16, &word1, 4);
    memcpy(s_last, pkt, sizeof(pkt));
    conn = s_conn;
    if (conn == BLE_HS_CONN_HANDLE_NONE) {
        return 0;
    }
    om = ble_hs_mbuf_from_flat(pkt, sizeof(pkt));
    if (om == NULL) {
        return 1;
    }
    return ble_gatts_notify_custom(conn, s_tx_handle, om);
}

int ble_link_ready(void)
{
    return s_notify;
}

void ble_link_on_bytes(ble_bytes_fn fn)
{
    s_on_bytes = fn;
}

int ble_link_send_text(const char *text, size_t length)
{
    struct os_mbuf *om;
    uint16_t conn;

    if (!s_notify || text == NULL || length == 0 || length > 20) {
        return 1;
    }
    conn = s_conn;
    if (conn == BLE_HS_CONN_HANDLE_NONE) {
        return 1;
    }
    om = ble_hs_mbuf_from_flat(text, length);
    if (om == NULL) {
        return 1;
    }
    return ble_gatts_notify_custom(conn, s_tx_handle, om);
}
