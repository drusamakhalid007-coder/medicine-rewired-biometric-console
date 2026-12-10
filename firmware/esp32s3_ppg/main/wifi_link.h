#pragma once

#include <stddef.h>

/* Join the lab network. Sending returns at once when the Pi is not connected. */
typedef void (*wifi_line_fn)(const char *line);

void wifi_link_start(void);
void wifi_link_on_line(wifi_line_fn fn);
void wifi_link_send(const char *data, size_t length);
int wifi_link_ready(void);
