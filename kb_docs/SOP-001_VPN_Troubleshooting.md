# SOP-001: Corporate VPN Connection & Troubleshooting

## Overview
All remote employees must connect via the Cisco AnyConnect / GlobalProtect client using `vpn.company.local` and company SSO credentials with MFA.

## Common Connection Fixes
1. **Error 412 / Timeout:** Verify home internet stability, disconnect from public captive portals, and switch protocol from UDP to TCP 443 in client settings.
2. **Repeated Drops:** Clear local DNS cache (`ipconfig /flushdns` on Windows) and restart the VPN client service.
3. **Certificate / Auth Failure:** Ensure system clock is synced automatically and re-authenticate MFA token.

## Escalation Criteria
If connection fails across two different networks after flushing DNS, escalate to L2 Network Operations with client logs.