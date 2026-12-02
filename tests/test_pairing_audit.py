from types import SimpleNamespace as NS
from pathlib import Path
import csv,json
from PIL import Image
import pytest
from reviewlab.common import write,sha,save_pil,csv_write,collect_records,validate_edit_pair
from reviewlab.generate import import_images

def make(tmp_path):
    a=tmp_path/'clean_a.png';b=tmp_path/'clean_b.png';protected=tmp_path/'protected.png'
    save_pil(Image.new('RGB',(64,64),(100,100,100)),a)
    save_pil(Image.new('RGB',(64,64),(180,180,180)),b)
    save_pil(Image.new('RGB',(64,64),(181,181,181)),protected)
    manifest=tmp_path/'manifest.json';write(manifest,dict(schema=1,images=[dict(id='a',category='object',prompt='Turn red',clean='clean_a.png',clean_sha256=sha(a))]))
    row=dict(image_id='a',method='hmin',source_model='flux',protected_path=str(protected),clean_path=str(b),mask='no_mask',settings_json=json.dumps({'pixel_epsilon_255':8}))
    table=tmp_path/'import.csv';csv_write(table,[row]);return a,b,protected,manifest,row,table

@pytest.mark.parametrize('override',[False,True])
def test_wrong_csv_clean_rejected(tmp_path,override):
    a,b,p,m,row,table=make(tmp_path)
    with pytest.raises(ValueError,match='manifest clean'):
        import_images(NS(manifest=m,csv=table,out=tmp_path/'out',allow_budget_mismatch=override))
    assert not (tmp_path/'out').exists()

def test_same_pixels_different_png_metadata_allowed(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    a,b,p,m,row,table=make(tmp_path)
    meta=PngInfo();meta.add_text('note','different encoding; exact same pixels')
    with Image.open(a) as im:im.save(b,pnginfo=meta)
    save_pil(Image.new('RGB',(64,64),(101,101,101)),p)
    assert sha(a)!=sha(b)
    import_images(NS(manifest=m,csv=table,out=tmp_path/'out'))
    assert len(collect_records([tmp_path/'out'],'protected'))==1

@pytest.mark.parametrize('field,value',[('seed',1),('prompt','different'),('settings',{'steps':99})])
def test_wrong_clean_edit_controls_rejected(field,value):
    p=dict(id='p',image_id='i',method='hmin',source='flux',epsilon=8,prompt='red',image_sha256='pbytes',clean_sha256='cbytes')
    e=dict(role='protected',protection_id='p',image_id='i',method='hmin',source='flux',epsilon=8,prompt='red',seed=0,settings={},clean_sha256='cbytes')
    c=dict(role='clean',prompt='red',seed=0,settings={},clean_sha256='cbytes');c[field]=value
    with pytest.raises(ValueError,match='mismatch'):validate_edit_pair(e,p,c)
