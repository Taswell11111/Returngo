import os
os.chdir(r"C:\Dev\Returngo")
import test_bounty_web as m
import datetime as _dt
sk='jeep'
r = m.get_rma_by_id(sk,'11134496')
approved = m.safe_parse_date_iso((r.get('rmaSummary') or {}).get('approvedAt') or r.get('approvedAt'))
print('approved', approved)
if approved:
    inbounds = m.fetch_parcelninja_inbounds(sk, approved, approved)
    print('inbounds len exact day', len(inbounds))
    lookup = {}
    for ib in inbounds:
        cds = str(ib.get('createDate',''))
        if len(cds) >=8:
            cd = _dt.datetime.strptime(cds[:8], '%Y%m%d').date()
            recipient = (ib.get('pickupInfo') or {}).get('recipient') or ''
            client_id = ib.get('clientId')
            key = (cd, recipient.lower().strip())
            lookup[key] = client_id
            recipient_first = recipient.lower().strip().split(' ')[0] if recipient else ''
            if recipient_first:
                lookup[(cd, recipient_first)] = client_id
    print('lookup keys containing nolimilise:')
    for k,v in lookup.items():
        if 'nolimilise' in (k[1] or ''):
            print(k,v)
    print('full lookup size', len(lookup))
else:
    print('no approved')
