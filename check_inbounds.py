import os
os.chdir(r"C:\Dev\Returngo")
import test_bounty_web as m
sk = 'jeep'
# Fetch the RMA
r = m.get_rma_by_id(sk, '11134496')
print('raw r keys:', sorted(r.keys()))
# derive dates similar to enrichment
rma_summary = r.get('rmaSummary') or {}
approved = m.safe_parse_date_iso(rma_summary.get('approvedAt') or r.get('approvedAt'))
requested = m.safe_parse_date_iso(rma_summary.get('requestedAt') or r.get('requestedAt'))
created = None
try:
    created_raw = rma_summary.get('createdAt') or r.get('createdAt')
    created = m._parse_pn_ts(str(created_raw)) if created_raw else None
except Exception:
    created = None
print('approved', approved, 'requested', requested, 'created', created)
min_window = approved or requested or created
max_window = approved or requested or created
print('min_window', min_window, 'max_window', max_window)
if min_window and max_window:
    inbounds = m.fetch_parcelninja_inbounds(sk, min_window, max_window)
    print('inbounds count', len(inbounds))
    for ib in inbounds:
        cid = ib.get('clientId')
        pick = (ib.get('pickupInfo') or {}).get('recipient')
        create = ib.get('createDate')
        supplier = ib.get('supplierReference')
        print('--- inbound', ib.get('id'), 'clientId=', cid, 'recipient=', pick, 'create=', create, 'supplierRef=', supplier)
        try:
            events = m._fetch_pn_inbound_events(sk, ib.get('id')) or {}
            evs = events.get('events') if isinstance(events, dict) else None
            if evs:
                print(' latest event:', evs[0].get('description'), evs[0].get('timeStamp'))
        except Exception as e:
            print('events fetch error', e)
else:
    print('no date window')
