import os
os.chdir(r"C:\Dev\Returngo")
import test_bounty_web as m
from datetime import timedelta
sk='jeep'
# get detail
r = m.get_rma_by_id(sk,'11134496')
print('got r keys', list(r.keys()))
json_data = r
customer_name = m.extract_customer_name(json_data)
print('customer_name', customer_name)
# derive dates
approved = m.safe_parse_date_iso((json_data.get('rmaSummary') or {}).get('approvedAt') or json_data.get('approvedAt'))
requested = m.safe_parse_date_iso((json_data.get('rmaSummary') or {}).get('requestedAt') or json_data.get('requestedAt'))
created = None
try:
    created_raw = (json_data.get('rmaSummary') or {}).get('createdAt') or json_data.get('createdAt')
    created = m._parse_pn_ts(str(created_raw)) if created_raw else None
except Exception:
    created = None
print('approved', approved, 'requested', requested, 'created', created)
# choose date_to_use like enrichment
date_to_use = approved or requested or created
print('date_to_use', date_to_use)
# build lookup from wide window
start = (date_to_use - timedelta(days=7)) if date_to_use else None
end = (date_to_use + timedelta(days=7)) if date_to_use else None
print('fetch window', start, end)
inbounds = m.fetch_parcelninja_inbounds(sk, start, end) if start and end else []
print('inbounds count', len(inbounds))
lookup = {}
for ib in inbounds:
    cds = str(ib.get('createDate',''))
    if len(cds) >=8:
        cd = __import__('datetime').datetime.strptime(cds[:8], '%Y%m%d').date()
        recipient = (ib.get('pickupInfo') or {}).get('recipient') or ''
        client_id = ib.get('clientId')
        key = (cd, recipient.lower().strip())
        lookup[key] = client_id
        recipient_first = recipient.lower().strip().split(' ')[0] if recipient else ''
        if recipient_first:
            lookup[(cd, recipient_first)] = client_id
# show entries with 'nolimilise'
for k,v in lookup.items():
    if 'nolimilise' in (k[1] or ''):
        print('FOUND lookup', k, v)
# try the matching logic
norm = str(customer_name).lower().strip().split(' ')[0]
full_name = str(customer_name).lower().strip()
print('norm', norm, 'full_name', full_name)
# same-day
from datetime import timedelta as _td
cd = date_to_use.date()
print('cd', cd)
print('direct lookup', lookup.get((cd, norm)), lookup.get((cd, full_name)))
# neighboring days
for delta in (_td(days=-1), _td(days=1)):
    kdate = (date_to_use + delta).date()
    print('neighbor', kdate, lookup.get((kdate, norm)), lookup.get((kdate, full_name)))
# substring search
for d_offset in (0, -1, 1):
    kdate = (date_to_use + _td(days=d_offset)).date()
    for (lk_date, lk_rec), cid in lookup.items():
        if lk_date == kdate and norm and norm in (lk_rec or ''):
            print('substring match', kdate, lk_rec, cid)
            raise SystemExit
print('no match')
