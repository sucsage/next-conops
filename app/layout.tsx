import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "Air Canvas — Hand Tracking",
  description: "วาดบนอากาศด้วย MediaPipe HandLandmarker",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="th">
      <body>{children}</body>
    </html>
  );
}
