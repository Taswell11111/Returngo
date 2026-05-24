import os
os.chdir(r"C:\Dev\Returngo")
import pandas as pd
import test_bounty_web as m
sk='jeep'
print('Fetching RMA detail...')
row = m._process_rma_for_df({'rmaId':'11134496'}, sk)
print('processed row keys:', list(row.keys()))
df = pd.DataFrame([row])
print('df columns before enrich:', df.columns.tolist())
enr = m.enrich_rma_dataframe(df, sk)
print('enriched row data:', enr[['rma_id','order_name','customer_name','requested_date','approved_date','client_id','inbound_status','inbound_update_date']].to_dict(orient='records'))
