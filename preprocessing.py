import re,unicodedata

def norm(s):
 s=unicodedata.normalize('NFKC',str(s)).lower().replace('’',"'")
 s=re.sub(r'https?://\S+',' url ',s);s=re.sub(r'[^\w\s\']',' ',s);return re.sub(r'\s+',' ',s).strip()
