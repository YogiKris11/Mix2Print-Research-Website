from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json, os, csv, urllib.parse
from efficient_model import MODEL as HYBRID_MODEL

ROOT = Path(__file__).resolve().parent

def read_materials(path):
    materials=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            _, name = line.split(',', 1)
            materials.append(name.strip())
    return sorted(materials)

MATERIALS = read_materials(ROOT/'data'/'official_node_vocabulary.txt')

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status, obj):
        body=json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path=urllib.parse.urlparse(self.path).path
        if path=='/api/health':
            return self.send_json(200, {'status':'ok','model':'pressure-corrected hybrid','training_records':HYBRID_MODEL.n_train,'materials':len(MATERIALS)})
        if path=='/api/materials':
            return self.send_json(200, {'materials':MATERIALS})
        if path=='/api/records':
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            term=q.get('q',[''])[0].lower()
            page=max(1,int(q.get('page',['1'])[0])); size=25
            rows=[]
            file=ROOT/'data'/'cect_cleaned_807_source_records.csv'
            if file.exists():
                with file.open(encoding='utf-8-sig',newline='') as f:
                    for row in csv.DictReader(f):
                        hay=' '.join(str(v) for v in row.values()).lower()
                        if not term or term in hay: rows.append(row)
            return self.send_json(200, {'total':len(rows),'page':page,'page_size':size,'rows':rows[(page-1)*size:page*size]})
        if path=='/':
            self.path='/index.html'
        return super().do_GET()

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path!='/api/predict':
            return self.send_json(404, {'error':'Not found'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if n>20000: return self.send_json(413, {'error':'Request too large'})
            payload=json.loads(self.rfile.read(n).decode())
            return self.send_json(200, HYBRID_MODEL.predict(payload))
        except (ValueError,TypeError,json.JSONDecodeError) as e:
            return self.send_json(400, {'error':str(e)})
        except Exception as e:
            return self.send_json(500, {'error':f'Prediction error: {e}'})

if __name__=='__main__':
    port=int(os.environ.get('PORT','8765')); host=os.environ.get('HOST','127.0.0.1')
    print(f'Mix2Print Research Website: http://127.0.0.1:{port}')
    print(f'Loaded the hybrid predictor using {HYBRID_MODEL.n_train} labelled C17 records and {len(MATERIALS)} material entries.')
    ThreadingHTTPServer((host,port),Handler).serve_forever()
