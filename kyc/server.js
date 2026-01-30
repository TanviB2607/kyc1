import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import mysql from 'mysql2/promise';
import { MongoClient, ServerApiVersion, GridFSBucket, ObjectId } from 'mongodb';
import path from 'path';
import { fileURLToPath } from 'url';

import axios from 'axios';
import FormData from 'form-data';

import livenessRoutes from "./routes/livenessRoutes.js";


const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json());

// ---- Serve static frontend (index.html) ----
app.use(express.static(path.join(__dirname, 'public')));

// ---- MySQL pool ----
const mysqlPool = await mysql.createPool({
  host: process.env.MYSQL_HOST,
  port: Number(process.env.MYSQL_PORT || 3306),
  user: process.env.MYSQL_USER,
  password: process.env.MYSQL_PASSWORD,
  database: process.env.MYSQL_DATABASE,
  waitForConnections: true,
  connectionLimit: 10
});

// ---- Mongo + GridFS (Atlas + ping) ----
const mongoClient = new MongoClient(process.env.MONGO_URI, {
  serverApi: { version: ServerApiVersion.v1, strict: true, deprecationErrors: true }
});

try {
  await mongoClient.connect();
  await mongoClient.db('admin').command({ ping: 1 });
  console.log('✅ MongoDB connected');
} catch (e) {
  console.error('❌ MongoDB connect error:', e);
  process.exit(1);
}

const mongoDb = mongoClient.db(process.env.MONGO_DB);
const bucket = new GridFSBucket(mongoDb, { bucketName: process.env.MONGO_BUCKET || 'kycFiles' });

// ---- Multer (memory) ----
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 2 * 1024 * 1024 } // 2MB/file; adjust as needed
});

// ---------- Helpers ----------
const uploadBufferToGridFS = (buffer, filename, contentType) =>
  new Promise((resolve, reject) => {
    const uploadStream = bucket.openUploadStream(filename, { metadata: { contentType } });
    uploadStream.end(buffer, err => (err ? reject(err) : resolve(uploadStream.id)));
  });

const deleteGridFsIfExists = async (id) => {
  if (!id) return;
  try { await bucket.delete(new ObjectId(id)); } catch {}
};

// Safely get nested value using dot paths
const getPath = (obj, path) => {
  try {
    return path.split('.').reduce((o, k) => (o && o[k] !== undefined ? o[k] : null), obj);
  } catch {
    return null;
  }
};

// Return first non-nullish among the paths
const pickFirst = (obj, ...paths) => {
  for (const p of paths) {
    const v = getPath(obj, p);
    if (v !== undefined && v !== null && v !== '') return v;
  }
  return null;
};

// Optional: convert DD/MM/YYYY -> YYYY-MM-DD for MySQL DATE columns
const toMysqlDate = (s) => {
  if (!s) return null;
  const m = /^(\d{2})[/-](\d{2})[/-](\d{4})$/.exec(String(s).trim());
  if (m) return `${m[3]}-${m[2]}-${m[1]}`;
  return s; // leave as-is for varchar or already-ISO
};

// ---- Call FastAPI for extraction and store directly in MySQL ----
async function runExtractionAndSaveToMysql(aadharBuf, panBuf, userId) {
  const form = new FormData();
  if (aadharBuf) form.append('aadhar', aadharBuf, { filename: 'aadhar.jpg' });
  if (panBuf) form.append('pan', panBuf, { filename: 'pan.jpg' });

  const apiUrl = process.env.KYC_API_URL || 'http://127.0.0.1:8001/predict';

  console.log('🔎 Calling FastAPI:', apiUrl);
  const { data } = await axios.post(apiUrl, form, {
    headers: form.getHeaders(),
    timeout: 60000
  });

  // Log raw response (trimmed)
  console.log('✅ FastAPI response received');
  try {
    console.log('↳ aadhar:', JSON.stringify(data?.aadhar || {}, null, 2));
    console.log('↳ pan   :', JSON.stringify(data?.pan || {}, null, 2));
  } catch {}

  // Support BOTH old ({pan:{fields:{...}}}) and new ({pan:{extracted_*}}) shapes
  const panBlock    = (data?.pan?.fields ?? data?.pan ?? {}) || {};
  const aadharBlock = (data?.aadhar?.fields ?? data?.aadhar ?? {}) || {};

  // Prefer Aadhaar for gender/UID, PAN for father+PAN number; name/DOB choose best available
  let extracted = {
    extracted_name:          pickFirst({ pan: panBlock, a: aadharBlock }, 'a.extracted_name', 'pan.extracted_name'),
    extracted_dob:           pickFirst({ pan: panBlock, a: aadharBlock }, 'a.extracted_dob', 'pan.extracted_dob'),
    extracted_gender:        pickFirst({ a: aadharBlock }, 'a.extracted_gender'),
    extracted_aadhar_number: pickFirst({ a: aadharBlock }, 'a.extracted_aadhar_number'),
    extracted_pan_number:    pickFirst({ pan: panBlock }, 'pan.extracted_pan_number'),
    extracted_father_name:   pickFirst({ pan: panBlock }, 'pan.extracted_father_name'),
    extraction_json:         JSON.stringify(data || {})
  };

  // If your MySQL column for DOB is DATE, enable this:
  // extracted.extracted_dob = toMysqlDate(extracted.extracted_dob);

  console.log('📝 Extracted (to write):', extracted);

  // Persist to MySQL
  const [result] = await mysqlPool.execute(
    `UPDATE users
       SET extracted_name=?,
           extracted_dob=?,
           extracted_gender=?,
           extracted_aadhar_number=?,
           extracted_pan_number=?,
           extracted_father_name=?,
           extraction_json=?
     WHERE id=?`,
    [
      extracted.extracted_name ?? null,
      extracted.extracted_dob ?? null,
      extracted.extracted_gender ?? null,
      extracted.extracted_aadhar_number ?? null,
      extracted.extracted_pan_number ?? null,
      extracted.extracted_father_name ?? null,
      extracted.extraction_json,
      userId
    ]
  );

  // mysql2 returns an OkPacket; affectedRows tells us if update matched.
  const affected = result?.affectedRows ?? 0;
  if (affected === 0) {
    console.warn(`⚠️ UPDATE affectedRows=0 for user id=${userId}. Check table name/primary key/columns.`);
  } else {
    console.log(`✅ MySQL updated for user id=${userId} (affectedRows=${affected})`);
  }

  return extracted;
}

// ---- Health ----
app.get('/health', (req, res) => res.json({ ok: true }));

// ---- Stream GridFS file by ID ----
app.get('/files/:id', (req, res) => {
  try {
    const _id = new ObjectId(req.params.id);
    bucket.openDownloadStream(_id)
      .on('file', (file) => {
        res.setHeader('Content-Type', file?.metadata?.contentType || 'application/octet-stream');
      })
      .on('error', () => res.sendStatus(404))
      .pipe(res);
  } catch {
    res.sendStatus(400);
  }
});

// ---- Registration API ----
app.post(
  '/api/register',
  upload.fields([{ name: 'aadhar', maxCount: 1 }, { name: 'pan', maxCount: 1 }]),
  async (req, res) => {
    const { name, phone, address } = req.body;

    if (!name || !phone || !address) {
      return res.status(400).json({ error: 'name, phone, address are required' });
    }

    const aadharFile = (req.files?.aadhar && req.files.aadhar[0]) || null;
    const panFile = (req.files?.pan && req.files.pan[0]) || null;

    let aadharId = null;
    let panId = null;

    try {
      // 1) Save images to GridFS
      if (aadharFile) {
        aadharId = (await uploadBufferToGridFS(
          aadharFile.buffer,
          aadharFile.originalname || 'aadhar.jpg',
          aadharFile.mimetype || 'image/jpeg'
        )).toHexString();
      }
      if (panFile) {
        panId = (await uploadBufferToGridFS(
          panFile.buffer,
          panFile.originalname || 'pan.jpg',
          panFile.mimetype || 'image/jpeg'
        )).toHexString();
      }

      // 2) Build URLs
      const base = process.env.BASE_URL?.replace(/\/$/, '') || `http://localhost:${process.env.PORT || 3000}`;
      const aadharUrl = aadharId ? `${base}/files/${aadharId}` : null;
      const panUrl = panId ? `${base}/files/${panId}` : null;

      // 3) Insert basic row
      const [result] = await mysqlPool.execute(
        `INSERT INTO users (name, phone, address, aadhar_file_id, pan_file_id, aadhar_url, pan_url)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
        [name, phone, address, aadharId, panId, aadharUrl, panUrl]
      );

      const userId = result.insertId;
      console.log(`🆕 User row inserted id=${userId}`);

      // 4) Run extraction (YOLO+OCR via FastAPI) and update row
      try {
        const extracted = await runExtractionAndSaveToMysql(
          aadharFile?.buffer || null,
          panFile?.buffer || null,
          userId
        );

        // 5) Respond with everything
        return res.status(201).json({
          message: 'User created',
          userId,
          aadhar_file_id: aadharId,
          pan_file_id: panId,
          aadhar_url: aadharUrl,
          pan_url: panUrl,
          ...extracted
        });
      } catch (exErr) {
        console.error('❌ Extraction failed:', exErr?.response?.data || exErr.message);
        // Still succeed; you can add a retry UI later
        return res.status(201).json({
          message: 'User created (extraction failed)',
          userId,
          aadhar_file_id: aadharId,
          pan_file_id: panId,
          aadhar_url: aadharUrl,
          pan_url: panUrl
        });
      }
    } catch (err) {
      // Clean up GridFS files if MySQL insert failed
      await deleteGridFsIfExists(aadharId);
      await deleteGridFsIfExists(panId);
      console.error(err);
      res.status(500).json({ error: 'Failed to register user' });
    }
  }
);

app.use("/api/liveness", livenessRoutes);

// ---- Fallback: send index.html for root ----
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

const PORT = Number(process.env.PORT || 3000);
app.listen(PORT, () => {
  console.log(`Server running on ${process.env.BASE_URL || `http://localhost:${PORT}`}`);
  console.log(`FastAPI URL: ${process.env.KYC_API_URL || 'http://127.0.0.1:8001/predict'}`);
});
