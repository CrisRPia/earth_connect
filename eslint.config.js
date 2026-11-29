import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import tseslint from 'typescript-eslint'
import { defineConfig, globalIgnores } from 'eslint/config'

const structuralRules = {
  complexity: ['error', 18],
  'max-lines-per-function': ['error', { max: 110, skipBlankLines: true, skipComments: true }],
  'max-depth': ['error', 4],
  'max-params': ['error', 6],
  'no-empty': ['error', { allowEmptyCatch: false }],
  'max-lines': ['error', { max: 650, skipBlankLines: true, skipComments: true }],
}

export default defineConfig([
  globalIgnores(['dist', 'dist-pages', 'exports', 'vendor/earth-index/earth_index_pb.ts']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      globals: globals.browser,
    },
  },
  {
    files: ['src/**/*.{ts,tsx}'],
    rules: {
      ...structuralRules,
      '@typescript-eslint/no-non-null-assertion': 'error',
    },
  },
  {
    files: ['src/**/*.generated.ts'],
    rules: {
      'max-lines': 'off',
    },
  },
  {
    files: ['cdn/public/_worker.js'],
    extends: [js.configs.recommended],
    languageOptions: {
      globals: {
        ...globals.serviceworker,
        caches: 'readonly',
      },
    },
    rules: structuralRules,
  },
  {
    files: ['scripts/**/*.mjs', 'vite.config.ts'],
    extends: [js.configs.recommended],
    languageOptions: {
      globals: globals.node,
    },
    rules: structuralRules,
  },
])
