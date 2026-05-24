import os
os.chdir(r'C:\Dev\Returngo')
import test_bounty_web as m
search_order = 'J18713'
search_rma = '11134496'
found = []
for sk in m.STORE_CONFIG:
    print('Checking store', sk)
    for status in m.ACTIVE_RG_STATUSES:
        rmas = m.fetch_returngo_rmas(sk, status=status)
        print(f' {sk} {status}: {len(rmas)} RMAs')
        for r in rmas:
            rma_id = str(r.get('rmaId', ''))
            order = str(m.extract_order_name(r)).strip()
            if search_order in order or search_rma == rma_id:
                found.append((sk, status, rma_id, order, r))
                print('  MATCH', sk, status, rma_id, order)
    if found:
        break
print('found count', len(found))
if found:
    sk, status, rma_id, order, r = found[0]
    print('raw r keys:', sorted(r.keys()))
    row = m._process_rma_for_df(r, sk)
    print('processed row keys:', sorted(row.keys()) if row else None)
    df = m.pd.DataFrame([row])
    print('df columns before enrich:', list(df.columns))
    enriched = m.enrich_rma_dataframe(df, sk)
    print('enriched row data:', enriched[['rma_id','order_name','customer_name','requested_date','approved_date','client_id','inbound_status','inbound_update_date']].to_dict(orient='records'))
else:
    print('No matching row found.')
