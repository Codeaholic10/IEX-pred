/** A static site: every page is plain HTML + JS, and the numbers are fetched in
 * the browser from the `live` branch (see lib/data.ts). Vercel serves it as is. */
const nextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
};

export default nextConfig;
