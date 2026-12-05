route:
  receiver: telegram
  group_by: [alertname]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 4h
receivers:
  - name: telegram
    telegram_configs:
      - bot_token: "__BOT_TOKEN__"
        chat_id: __CHAT_ID__
        send_resolved: true
        message: "{{ .CommonAnnotations.summary }}\n{{ .CommonAnnotations.description }}"
# Без Telegram: замість telegram_configs використай
#   webhook_configs: [{url: "https://webhook.site/<твій-uuid>"}]