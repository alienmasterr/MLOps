route:
  receiver: telegram
  group_by: [alertname]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 4h
receivers:
  - name: telegram
    webhook_configs:
      - url: "http://localhost:5001/webhook"