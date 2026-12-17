const crypto = require("node:crypto");
const http = require("node:http");
const path = require("node:path");

require("dotenv").config({ path: path.join(__dirname, "..", ".env") });
const nodemailer = require("nodemailer");

const host = process.env.VET_NODEMAILER_HOST || "127.0.0.1";
const port = Number(process.env.VET_NODEMAILER_PORT || "3001");
const authToken = process.env.VET_NODEMAILER_TOKEN || "";
const smtpHost = process.env.VET_SMTP_HOST || "";
const smtpPort = Number(process.env.VET_SMTP_PORT || "587");
const smtpUsername = process.env.VET_SMTP_USERNAME || "";
const smtpPassword = process.env.VET_SMTP_PASSWORD || "";
const smtpFrom = process.env.VET_SMTP_FROM || "";
const smtpStartTls = process.env.VET_SMTP_STARTTLS !== "0";

function failStartup(message) {
  console.error(`Nodemailer sidecar configuration error: ${message}`);
  process.exit(1);
}

if (host !== "127.0.0.1" && host !== "localhost") {
  failStartup("VET_NODEMAILER_HOST must be 127.0.0.1 or localhost");
}
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  failStartup("VET_NODEMAILER_PORT is invalid");
}
if (authToken.length < 32) {
  failStartup("VET_NODEMAILER_TOKEN must contain at least 32 characters");
}
if (!smtpHost || !smtpFrom) {
  failStartup("VET_SMTP_HOST and VET_SMTP_FROM are required");
}
if (Boolean(smtpUsername) !== Boolean(smtpPassword)) {
  failStartup("VET_SMTP_USERNAME and VET_SMTP_PASSWORD must be set together");
}
if (!smtpStartTls && smtpPort !== 465) {
  failStartup("VET_SMTP_STARTTLS must be enabled unless VET_SMTP_PORT is 465");
}

const transporter = nodemailer.createTransport({
  host: smtpHost,
  port: smtpPort,
  secure: smtpPort === 465,
  requireTLS: smtpStartTls && smtpPort !== 465,
  auth: smtpUsername ? { user: smtpUsername, pass: smtpPassword } : undefined,
  connectionTimeout: Number(process.env.VET_SMTP_TIMEOUT || "10") * 1000,
  greetingTimeout: Number(process.env.VET_SMTP_TIMEOUT || "10") * 1000,
  socketTimeout: Number(process.env.VET_SMTP_TIMEOUT || "10") * 1000,
});

function authorized(request) {
  const expected = `Bearer ${authToken}`;
  const actual = request.headers.authorization || "";
  const expectedBuffer = Buffer.from(expected);
  const actualBuffer = Buffer.from(actual);
  return expectedBuffer.length === actualBuffer.length
    && crypto.timingSafeEqual(expectedBuffer, actualBuffer);
}

function sendJson(response, status, body) {
  response.writeHead(status, { "Content-Type": "application/json" });
  response.end(JSON.stringify(body));
}

const server = http.createServer(async (request, response) => {
  if (request.method === "GET" && request.url === "/health") {
    sendJson(response, 200, { status: "ok" });
    return;
  }

  if (request.method !== "POST" || request.url !== "/send") {
    sendJson(response, 404, { error: "Not found" });
    return;
  }
  if (!authorized(request)) {
    sendJson(response, 401, { error: "Unauthorized" });
    return;
  }

  let body = "";
  request.on("data", (chunk) => {
    body += chunk;
    if (body.length > 64 * 1024) {
      request.destroy();
    }
  });
  request.on("end", async () => {
    try {
      const payload = JSON.parse(body);
      if (
        typeof payload.to !== "string"
        || typeof payload.subject !== "string"
        || typeof payload.text !== "string"
        || !payload.to
        || !payload.subject
        || !payload.text
      ) {
        sendJson(response, 400, { error: "Invalid email payload" });
        return;
      }
      await transporter.sendMail({
        from: smtpFrom,
        to: payload.to,
        subject: payload.subject,
        text: payload.text,
      });
      sendJson(response, 200, { status: "sent" });
    } catch (error) {
      console.error("Nodemailer delivery failed:", error instanceof Error ? error.message : "unknown error");
      sendJson(response, 502, { error: "Email delivery failed" });
    }
  });
});

server.listen(port, host, () => {
  console.log(`Nodemailer sidecar listening on http://${host}:${port}`);
});
