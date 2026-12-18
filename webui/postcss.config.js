import autoprefixer from "autoprefixer";
import tailwindcss from "tailwindcss";

import scalableType from "./postcss-scalable-type.js";

export default {
  // Tailwind first, so the sizes it generates are rewritten too.
  plugins: [tailwindcss, scalableType, autoprefixer],
};
