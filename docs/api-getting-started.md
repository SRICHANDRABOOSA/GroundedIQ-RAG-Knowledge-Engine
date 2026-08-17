# API getting started

Base URL: `https://api.northline.example/v1`

Authenticate with a bearer token issued in the dashboard. Tokens expire after 90 days.

Create a shipment quote:

```
POST /v1/quotes
```

Required fields: `origin_zip`, `destination_zip`, `weight_lb`, `freight_class`.

Rate limits: Standard plans are 120 requests per minute. Enterprise default is 1,200 requests per minute.

Idempotency: send `Idempotency-Key` on POST /v1/shipments. Keys are honored for 24 hours.

Sandbox traffic must use `https://sandbox.northline.example/v1` and never production tokens.
