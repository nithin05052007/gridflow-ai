"""Lossless field-value export of all raw ACN sessions. No numeric conversion."""
import csv
import gzip
import json
import os
import time
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(r'D:\yourfile\ACN-Data-Static-main\time series data')
DEST = Path(__file__).resolve().parent
OUTPUT = DEST / 'ACN_original_all_readings.csv'
PARTIAL = OUTPUT.with_suffix('.csv.partial')
csv.field_size_limit(100_000_000)

def header(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return next(csv.reader(stream))

def main():
    if OUTPUT.exists():
        raise FileExistsError('Existing export found; refusing to overwrite it.')
    files = sorted(ROOT.rglob('*.csv.gz'))
    print(f'SOURCE FILES: {len(files):,}', flush=True)
    columns = []
    schemas = Counter()
    headers = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, names in enumerate(pool.map(header, files), 1):
            if len(names) != len(set(names)):
                raise ValueError(f'Duplicate column names in {files[i-1]}')
            headers.append(names)
            schemas[tuple(names)] += 1
            for name in names:
                if name not in columns:
                    columns.append(name)
            if i % 5000 == 0:
                print(f'HEADERS {i:,}/{len(files):,}', flush=True)
    if 'source_file' in columns:
        raise ValueError('Source already has a source_file column')
    print('ORIGINAL COLUMNS: ' + repr(columns), flush=True)
    total = 0
    damaged_sources = []
    started = time.time()
    manifest = DEST / 'source_file_row_counts.csv'
    with PARTIAL.open('wb', buffering=8*1024*1024) as out, manifest.open('w', encoding='utf-8', newline='') as audit:
        header_buffer = io.StringIO(newline='')
        csv.writer(header_buffer).writerow(columns + ['source_file'])
        out.write(header_buffer.getvalue().encode('utf-8'))
        counts = csv.writer(audit)
        counts.writerow(['source_file', 'original_data_rows', 'exported_data_rows'])
        for i, (path, names) in enumerate(zip(files, headers), 1):
            relative = path.relative_to(ROOT).as_posix()
            indices = [columns.index(name) for name in names]
            count = 0
            with gzip.open(path, 'rb') as stream:
                raw_header = stream.readline().decode('utf-8-sig')
                if next(csv.reader([raw_header])) != names:
                    raise ValueError(f'Source header changed: {relative}')
                chunks = []
                stream_error = ''
                while True:
                    try:
                        chunk = stream.read1(1024 * 1024)
                    except (OSError, EOFError) as exc:
                        stream_error = f'{type(exc).__name__}: {exc}'
                        break
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw = b''.join(chunks)
            if stream_error:
                damaged_sources.append([relative, stream_error, len(raw)])
            if names == columns and b'"' not in raw and b'\r' not in raw and b'\n\n' not in raw:
                # Unquoted CSV with identical schema: copy original field bytes directly.
                # Only add source provenance at the end of each record.
                suffix = b',' + relative.encode('utf-8') + b'\n'
                if raw:
                    count = raw.count(b'\n') + (not raw.endswith(b'\n'))
                    body = raw if raw.endswith(b'\n') else raw + b'\n'
                    out.write(body.replace(b'\n', suffix))
            else:
                reader = csv.reader(io.StringIO(raw.decode('utf-8'), newline=''))
                buffer = io.StringIO(newline='')
                writer = csv.writer(buffer)
                batch = []
                for row in reader:
                    if len(row) != len(names):
                        raise ValueError(f'Unexpected field count in {relative} row {count+2}: {len(row)}')
                    if names == columns:
                        merged = row + [relative]
                    else:
                        merged = [''] * len(columns) + [relative]
                        for j, field in zip(indices, row):
                            merged[j] = field
                    batch.append(merged)
                    count += 1
                    if len(batch) == 8192:
                        writer.writerows(batch)
                        batch.clear()
                writer.writerows(batch)
                out.write(buffer.getvalue().encode('utf-8'))
            counts.writerow([relative, count, count])
            total += count
            if i % 1000 == 0 or i == len(files):
                out.flush()
                print(f'EXPORTED {i:,}/{len(files):,} files; {total:,} rows; {PARTIAL.stat().st_size/1e9:.2f} GB; {time.time()-started:.0f}s', flush=True)
        out.flush()
        os.fsync(out.fileno())
    PARTIAL.rename(OUTPUT)
    report = dict(source_root=str(ROOT), source_files=len(files), total_data_rows=total,
                  original_columns=columns, added_provenance_column='source_file',
                  output=str(OUTPUT), output_bytes=OUTPUT.stat().st_size,
                  cleaning=False, filtering=False, resampling=False, numeric_conversion=False,
                  missing_fields='Empty cells only for columns absent in a source schema',
                  schemas=[dict(columns=list(k), files=v) for k,v in schemas.items()])
    (DEST / 'export_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (DEST / 'damaged_source_files.csv').open('w', encoding='utf-8', newline='') as damaged_file:
        damaged_writer = csv.writer(damaged_file)
        damaged_writer.writerow(['source_file', 'read_error', 'recovered_body_bytes'])
        damaged_writer.writerows(damaged_sources)
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
