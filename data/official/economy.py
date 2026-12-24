"""Convert the bundled BNS and NBK workbooks into monthly series."""
import openpyxl,pandas as pd
def rows(code):
    return openpyxl.load_workbook(f'macro/{code}.xlsx',data_only=True,read_only=True).worksheets[0].values
def build():
    fx={}
    for y,id in enumerate([97929,106684,115788,140670],2023):
        row=next(r for r in rows(id) if 'USD' in r)
        for m,v in enumerate([v for j,v in enumerate(row[3:19]) if j%4!=3],1):
            if v: fx[y,m]=v
    data=[]
    for r in rows('cpi'):
        if isinstance(r[0],int): y=r[0];m=0
        elif isinstance(r[1],(int,float)):
            m+=1
            if (y,m) in fx: data.append([f'{y}-{m:02}',r[9]-100,r[10]-100,fx[y,m]])
    table=pd.DataFrame(data,columns=['month','cpi','food','usd'])
    assert len(table)>=47 and table.month.is_unique
    table.round(3).to_csv('economy.csv',index=False)
if __name__=='__main__':build()
