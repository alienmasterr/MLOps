route:
  receiver: email
  group_by: [alertname]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 4h
receivers:
  - name: email
    email_configs:
      - to: "__EMAIL_TO__"
        from: "__SMTP_USER__"
        smarthost: "smtp.gmail.com:587"
        auth_username: "__SMTP_USER__"
        auth_password: "__SMTP_PASSWORD__"
        require_tls: true
        send_resolved: true
        headers:
          Subject: "[toxicity-mlops] {{ .CommonLabels.alertname }}: {{ .CommonAnnotations.summary }}"
        text: |
          {{ .CommonAnnotations.summary }}
          {{ .CommonAnnotations.description }}

          {{ range .Alerts }}started: {{ .StartsAt }}
          {{ end }}