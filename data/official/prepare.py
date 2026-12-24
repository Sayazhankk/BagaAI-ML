"""Select comparable retail products from official weekly tables."""
import re
from pathlib import Path
from io import BytesIO
import xlrd,openpyxl,pandas as pd

products={'картофель':'Картоп','морковь':'Сәбіз','лук репчатый':'Пияз',
          'капуста белокочанная':'Қырыққабат','сахар-песок':'Қант'}
products.update({'мука':'Ұн','хлеб':'Нан','рожки':'Макарон','рис ':'Күріш','крупа греч':'Қарақұмық','масло подс':'Күнбағыс майы','масло слив':'Сары май','яйца':'Жұмыртқа','творог':'Сүзбе','кефир':'Айран'})
cities='Астана Алматы Шымкент Ақтау Ақтөбе Атырау Жезқазған Көкшетау Қарағанды Қонаев Қостанай Қызылорда Орал Өскемен Павлодар Петропавл Семей Талдықорған Тараз Түркістан'.split()
ru='астана алматы шымкент актау актобе атырау жезказган кокшетау караганда конаев костанай кызылорда уральск усть-каменогорск павлодар петропавловск семей талдыкорган тараз туркестан'.split()
months='января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()
def extract(p):
    raw=p.read_bytes()
    if raw.startswith(b'PK'):
        w=openpyxl.load_workbook(BytesIO(raw),read_only=True,data_only=True)
        sheets=([list(row) for row in s.iter_rows(max_row=40,max_col=24,values_only=True)] for s in reversed(w.worksheets))
    else:
        w=xlrd.open_workbook(file_contents=raw)
        sheets=([s.row_values(i) for i in range(s.nrows)] for s in reversed(w.sheets()))
    for rows in sheets:
        title=' '.join(str(x) for row in rows[:2] for x in row if x).lower()
        if 'средние цены' in title and 'индекс' not in title: break
    else: raise ValueError('price sheet missing')
    d,m,y=re.search(r'(\d{1,2})\s+([а-я]+)\s+(20\d\d)',title).groups()
    date=pd.Timestamp(int(y),months.index(m)+1,int(d))
    clean=lambda v:' '.join(str(v).lower().replace('г.','').split())
    header=next([re.sub(r' *[0-9][)]$', '',clean(v)) for v in row] for row in rows if 'алматы' in map(clean,row))
    out=[]
    for r in rows:
        label=next((k for k in products if clean(r[0]).startswith(k)),None)
        if label not in products: continue
        for code,city in zip(ru,cities):
            header=[v.replace('петропавлск','петропавловск') for v in header]
            if code not in header: raise ValueError(str(header))
            price=r[header.index(code)]
            price=pd.to_numeric(price,errors="coerce")
            if pd.notna(price) and price>0:
                out.append([date,city,products[label],float(price),p.name])
    if not out: raise ValueError(title)
    return out
if __name__=='__main__':
    records=[]
    for p in sorted(Path('raw').glob('[0-9]*')):
        if not p.name.isdigit(): continue
        try: records.extend(extract(p))
        except Exception as e: print('CHECK',p,e)
    data=pd.DataFrame(records,columns=['date','city','product','price','source_id'])
    data=data.sort_values(['date','city','product','source_id']).drop_duplicates(['date','city','product'],keep='last')
    print(data.groupby(data.date.dt.year).agg({'date':['min','max','nunique'],'price':'size'}))
    print(data.groupby(['city','product']).size())
    data['unit']=data['product'].map({'Күнбағыс майы':'л','Айран':'л','Жұмыртқа':'10 дана'}).fillna('кг')
    if len(data)<60000 or data.date.nunique()<207: raise ValueError('Incomplete data')
    data.to_csv('prices.csv',index=False)
