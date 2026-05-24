import os
os.chdir(r"C:\Dev\Returngo")
import test_bounty_web as m
from datetime import timedelta
sk = 'jeep'
r = m.get_rma_by_id(sk, '11134496')
print('raw r keys:', sorted(r.keys()))
rma_summary = r.get('rmaSummary') or {}
created_raw = rma_summary.get('createdAt') or r.get('createdAt')
created = None
try:
    created = m._parse_pn_ts(str(created_raw)) if created_raw else None
except Exception:
    created = None
if created:
    s = created - timedelta(days=14)
    e = created + timedelta(days=14)
    print('search window', s, e)
    inbounds = m.fetch_parcelninja_inbounds(sk, s, e)
    print('inbounds count', len(inbounds))
    for ib in inbounds:
        print('--- inbound', ib.get('id'), 'clientId=', ib.get('clientId'), 'recipient=', (ib.get('pickupInfo') or {}).get('recipient'), 'create=', ib.get('createDate'))
        try:
            ev = m._fetch_pn_inbound_events(sk, ib.get('id')) or {}
            evs = ev.get('events') if isinstance(ev, dict) else None
            if evs:
                print(' latest event:', evs[0].get('description'), evs[0].get('timeStamp'))
        except Exception as e:
            print('events fetch error', e)
else:
    print('no created date')
